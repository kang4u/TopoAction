"""Beam search over residual code paths with pluggable boundary metrics (M1–M5 share everything else).

Per level l, every active beam is extended by every codeword of C_l and the candidates are decoded (batched).
  S(pi)     = D_geo + lam_b * D_proxy + lam_r * R          -> shortlist of size k_eval per sample
  labels    : exact semantic labels for the shortlist (SBRQ: certified elements read from the signed bound,
              exact evaluation only for candidates with an uncertified element)
  J_aug(pi) = D_geo + lam_s * D_sem + lam_b * D_proxy + lam_r * R   -> keep top-B shortlisted as beams
  terminal  : J_SRD(pi) = D_geo + lam_s * D_sem + lam_r * R_term over all exactly-labelled terminal candidates
Methods (proxy / exact labels):
  geo_beam  none / none (lam_s = 0)          sem_beam  none / shortlist
  sym_brq   sign-blind |u.dp| / shortlist    em_beam   exact signed margin of every candidate / free
  sbrq      signed lifted bound / certified + uncertified-only   sbrq_nocert  signed bound / shortlist
Full-label variants (D25): beams and terminal choice use J = D_geo + lam_s D_sem + lam_r R over every labelled
candidate (no proxy term in J):
  em_full   exact labels of all candidates (exact semantic beam search; the reference for the beam approximation)
  sbrq_cps  certified pre-screening: certificate (cfg.cert) for all candidates; exact labels only for the k_eval
            best uncertified candidates ranked by D_geo + lam_b D_proxy (signed lifted bound); unlabelled candidates
            are dropped. If at every level at most k_eval candidates are uncertified, the result equals em_full
            (per-sample flag `equiv`).
  sbrq_bnb  certified + lazy exact evaluation: uncertified candidates are evaluated in increasing D_geo order while
            D_geo <= tau (B-th best J among labelled candidates; best J at a terminal-only level). Since D_sem >= 0,
            J >= D_geo, so no skipped candidate can enter the beam or win the terminal choice: the result equals
            em_full (up to exact ties) with adaptive exact cost (`bnb_chunk` evaluations per sample per round).
Elementary predicates: 8 poses x 4 corners per predicate type; D_proxy = sum_type w sum_elem [(kappa m - b)/sigma]_+^2.
Ablations (defaults reproduce the methods above exactly):
  proxy  '' (method default: symmetric for sym_brq, lifted otherwise) | lifted | symmetric | taylor1 | taylor2 | isotropic
  cert   SBRQ certificate: lifted (affine domain, decides flips and non-flips) | lipschitz (|dp| < m, non-flips only)
         | union (lifted or lipschitz) | none (no certificate; sbrq_bnb then = lazy exact search). All are sound, so the
         selected codes are identical; only the cost changes. Every certificate has a 1 mm floating-point guard band
         (torch_geometry.certify_elements, D33): elements closer than 1 mm to the boundary are evaluated exactly.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import torch

from topoaction.search.torch_geometry import EdgeBatch, certify_elements, corners_t, pose_bound, signed_bound

METHODS = ("geo_beam", "sem_beam", "sym_brq", "em_beam", "sbrq", "sbrq_nocert", "em_full", "sbrq_cps", "sbrq_bnb")
FULL = ("em_full", "sbrq_cps", "sbrq_bnb")


@dataclass
class SearchConfig:
    method: str = "sbrq"
    beam: int = 8
    k_eval: int = 16
    depth: int = 2  # fixed depth (terminal only at this level) unless variable_depth
    variable_depth: bool = False
    max_depth: int = 0  # variable depth only: cap on the number of levels (0 = all L levels of the model)
    lam_s: float = 1.0
    lam_b: float = 0.05
    lam_r: float = 0.0
    sigma: float = 0.1
    kappa: float = 0.0
    weights: Dict[str, float] = field(default_factory=lambda: {"dac": 1.0, "red": 1.0})
    proxy: str = ""  # ablation of the proxy bound; "" = method default
    cert: str = "lifted"  # ablation of the SBRQ certificate
    bnb_chunk: int = 16  # sbrq_bnb: uncertified candidates evaluated per sample per round


@dataclass
class Counters:
    decoder_calls: int = 0
    exact_candidates: int = 0  # candidate trajectories evaluated exactly (per predicate type with an applicable region)
    certified_candidates: int = 0  # shortlisted candidates whose labels were fully determined by the certificate
    overflow: int = 0  # sbrq_cps: (sample, level) pairs with more than k_eval uncertified candidates

    def add(self, other: "Counters") -> None:
        self.decoder_calls += other.decoder_calls
        self.exact_candidates += other.exact_candidates
        self.certified_candidates += other.certified_candidates
        self.overflow += other.overflow


def _hinge(b, m, cfg):
    return (((cfg.kappa * m - b) / cfg.sigma).clamp_min(0.0)) ** 2


class BeamSearcher:
    def __init__(self, model, cfg: SearchConfig, bits_per_level: List[int]):
        assert cfg.method in METHODS
        assert cfg.proxy in ("", "lifted", "symmetric", "taylor1", "taylor2", "isotropic")
        assert cfg.cert in ("lifted", "lipschitz", "union", "none")
        self.model, self.cfg = model, cfg
        self.bits = bits_per_level
        Lmax = cfg.max_depth if (cfg.variable_depth and cfg.max_depth) else len(bits_per_level)
        assert 1 <= Lmax <= len(bits_per_level)
        self.max_depth = Lmax
        self.r_len = (Lmax - 1).bit_length() if cfg.variable_depth else 0  # ceil(log2 Lmax) bits for the depth symbol

    def _rate(self, level: int, terminal: bool) -> float:
        return float(sum(self.bits[:level]) + (self.r_len if terminal else 0))

    @torch.no_grad()
    def search(self, traj: torch.Tensor, regions: Dict[str, EdgeBatch]):
        """traj (N, 8, 3); regions: predicate -> EdgeBatch over the same N samples.

        Returns dict with codes (N, L) (-1 beyond depth), depth (N,), recon (N, 8, 3), and counters.
        """
        cfg, model = self.cfg, self.model
        N, dev = len(traj), traj.device
        ctr = Counters()
        ref_c = corners_t(traj).reshape(N, 32, 2)
        feats, y0 = {}, {}
        for name, eb in regions.items():
            feats[name] = eb.features(ref_c)
            y0[name] = (feats[name]["q"] > 0).all(-1)
        L = model.cfg.levels
        max_level = self.max_depth if cfg.variable_depth else cfg.depth
        z = torch.zeros(N, 1, model.cfg.latent, device=dev)
        codes = torch.zeros(N, 1, 0, dtype=torch.long, device=dev)
        best_j = torch.full((N,), float("inf"), device=dev)
        best_codes = torch.full((N, L), -1, dtype=torch.long, device=dev)
        best_depth = torch.zeros(N, dtype=torch.long, device=dev)
        best_recon = traj.clone()
        equiv = torch.ones(N, dtype=torch.bool, device=dev)
        n_exact = torch.zeros(N, dtype=torch.long, device=dev)  # per-sample exact candidate evaluations (FULL methods)
        best = {"j": best_j, "codes": best_codes, "depth": best_depth, "recon": best_recon}

        for level in range(1, max_level + 1):
            cb = model.codebooks[level - 1].embed  # (K, D)
            K = cb.shape[0]
            Bp = z.shape[1]
            cz = (z[:, :, None, :] + cb[None, None]).reshape(N, Bp * K, -1)
            ccodes = torch.cat([codes[:, :, None, :].expand(-1, -1, K, -1).reshape(N, Bp * K, level - 1),
                                torch.arange(K, device=dev).repeat(Bp)[None, :, None].expand(N, -1, 1)], -1)
            C = cz.shape[1]
            poses = model.decode_latent(cz)  # (N, C, 8, 3)
            ctr.decoder_calls += N * C
            cc = corners_t(poses).reshape(N, C, 32, 2)
            d_geo = (cc - ref_c[:, None]).pow(2).sum(-1).mean(-1)  # corner MSE (m^2)
            rate = self._rate(level, terminal=False)
            if cfg.method in FULL:
                z, codes, done = self._full_label_level(level, max_level, N, C, cc, ref_c, d_geo, rate, feats, y0,
                                                        regions, ctr, cz, ccodes, poses, equiv, best, n_exact)
                if done:
                    break
                continue

            proxy = torch.zeros(N, C, device=dev)
            exact_all = {}
            if cfg.method in ("sym_brq", "sbrq", "sbrq_nocert", "em_beam"):
                for name, eb in regions.items():
                    f, w = feats[name], cfg.weights[name]
                    if cfg.method == "em_beam":
                        g = eb.exact_margin(cc.reshape(N, C * 32, 2)).reshape(N, C, 32)
                        ctr.exact_candidates += int(eb.applicable.sum()) * C
                        exact_all[name] = g
                        b = f["q"][:, None] * torch.where(eb.applicable[:, None, None], g, torch.zeros_like(g))
                    else:
                        mode = cfg.proxy or ("symmetric" if cfg.method == "sym_brq" else "lifted")
                        if mode in ("lifted", "symmetric"):
                            b, _ = signed_bound(ref_c, cc, f, mode)
                        else:
                            b = pose_bound(traj, poses, f, mode)
                    h = _hinge(b, f["m"][:, None], cfg).sum(-1)
                    proxy = proxy + w * torch.where(eb.applicable[:, None], h, torch.zeros_like(h))
            score = d_geo + cfg.lam_b * proxy + cfg.lam_r * rate
            assert torch.isfinite(score).all(), "non-finite search score"
            k = min(cfg.k_eval, C)
            sidx = score.topk(k, dim=1, largest=False).indices  # (N, k)
            gather = lambda x: x.gather(1, sidx.view(N, k, *([1] * (x.dim() - 2))).expand(-1, -1, *x.shape[2:]))  # noqa

            # semantic labels of the shortlist
            d_sem = torch.zeros(N, k, device=dev)
            if cfg.method != "geo_beam":
                s_cc = gather(cc)
                for name, eb in regions.items():
                    f, w = feats[name], cfg.weights[name]
                    if cfg.method == "em_beam":
                        lab = (gather(exact_all[name]) > 0).all(-1)
                    elif cfg.method == "sbrq":
                        # |dp| < m: no boundary within reach -> same side (b > 0 there); guard band D33
                        b, valid = certify_elements(ref_c, s_cc, f, cfg.cert)
                        # an element is decided if certified; candidate decided if all elements certified, or an
                        # originally compliant element certifiably flips (then the trajectory label is violated)
                        flips_cert = (valid & (b < 0) & (f["q"][:, None] > 0)).any(-1)
                        all_cert = valid.all(-1)
                        lab_cert = torch.where(all_cert, ((f["q"][:, None] * torch.sign(b)) > 0).all(-1),
                                               torch.zeros_like(all_cert))
                        need = ~(all_cert | flips_cert) & eb.applicable[:, None]
                        lab = lab_cert & ~flips_cert
                        n_need = int(need.sum())
                        ctr.certified_candidates += int(((all_cert | flips_cert) & eb.applicable[:, None]).sum())
                        if n_need:  # exact evaluation only for the undecided candidates
                            si, ci = need.nonzero(as_tuple=True)
                            g = eb.rows(si).exact_margin(s_cc[si, ci])  # (n_need, 32)
                            lab = lab.clone()
                            lab[si, ci] = (g > 0).all(-1)
                            ctr.exact_candidates += n_need
                    else:
                        g = eb.exact_margin(s_cc.reshape(N, k * 32, 2)).reshape(N, k, 32)
                        ctr.exact_candidates += int(eb.applicable.sum()) * k
                        lab = (g > 0).all(-1)
                    flip = (lab != y0[name][:, None]) & eb.applicable[:, None]
                    d_sem = d_sem + w * flip.float()

            s_geo, s_proxy = gather(d_geo), gather(proxy)
            j_aug = s_geo + cfg.lam_s * d_sem + cfg.lam_b * s_proxy + cfg.lam_r * rate
            terminal = cfg.variable_depth or level == cfg.depth
            if terminal:
                j_srd = s_geo + cfg.lam_s * d_sem + cfg.lam_r * self._rate(level, terminal=True)
                jb, jbi = j_srd.min(1)
                upd = jb < best_j
                best_j = torch.where(upd, jb, best_j)
                sel_codes = gather(ccodes)[torch.arange(N, device=dev), jbi]
                pad = torch.full((N, L - level), -1, dtype=torch.long, device=dev)
                best_codes = torch.where(upd[:, None], torch.cat([sel_codes, pad], 1), best_codes)
                best_depth = torch.where(upd, torch.full_like(best_depth, level), best_depth)
                best_recon = torch.where(upd[:, None, None], gather(poses)[torch.arange(N, device=dev), jbi],
                                         best_recon)
            if level < max_level:
                nb = min(cfg.beam, k)
                keep = j_aug.topk(nb, dim=1, largest=False).indices
                bidx = sidx.gather(1, keep)
                z = cz.gather(1, bidx[..., None].expand(-1, -1, cz.shape[-1]))
                codes = ccodes.gather(1, bidx[..., None].expand(-1, -1, ccodes.shape[-1]))
        if cfg.method in FULL:
            best_codes, best_depth, best_recon = best["codes"], best["depth"], best["recon"]
        return {"codes": best_codes, "depth": best_depth, "recon": best_recon, "counters": ctr, "equiv": equiv,
                "n_exact": n_exact}

    def _full_label_level(self, level, max_level, N, C, cc, ref_c, d_geo, rate, feats, y0, regions, ctr, cz, ccodes,
                          poses, equiv, best, n_exact):
        """One level of em_full / sbrq_cps / sbrq_bnb. Updates best/equiv/ctr/n_exact in place."""
        cfg, dev, L = self.cfg, cc.device, self.model.cfg.levels
        d_sem = torch.zeros(N, C, device=dev)
        known = torch.ones(N, C, dtype=torch.bool, device=dev)
        terminal = cfg.variable_depth or level == cfg.depth
        if cfg.method == "em_full":
            for name, eb in regions.items():
                g = eb.exact_margin(cc.reshape(N, C * 32, 2)).reshape(N, C, 32)
                ctr.exact_candidates += int(eb.applicable.sum()) * C
                n_exact += eb.applicable.long() * C
                flip = ((g > 0).all(-1) != y0[name][:, None]) & eb.applicable[:, None]
                d_sem = d_sem + cfg.weights[name] * flip.float()
        elif cfg.method == "sbrq_bnb":
            info = []
            for name, eb in regions.items():
                dec, lab = self._certify(name, eb, feats[name], ref_c, cc, ctr)[:2]
                info.append([name, eb, dec, lab])
            known = torch.stack([d for _, _, d, _ in info], 0).all(0)
            inf = torch.full_like(d_geo, float("inf"))
            need_k = 1 if (terminal and level >= max_level) else min(cfg.beam, C)
            while True:
                d_sem = sum(cfg.weights[nm] * ((lab != y0[nm][:, None]) & eb.applicable[:, None]).float()
                            for nm, eb, _, lab in info)
                j = torch.where(known, d_geo + cfg.lam_s * d_sem, inf)
                tau = j.topk(need_k, dim=1, largest=False).values[:, -1]
                cand = ~known & (d_geo <= tau[:, None])
                if not cand.any():
                    break
                s = torch.where(cand, d_geo, inf)
                val, idx = s.topk(min(cfg.bnb_chunk, C), dim=1, largest=False)
                sel = torch.zeros_like(known).scatter_(1, idx, torch.isfinite(val))
                for item in info:
                    nm, eb, dec, lab = item
                    need = sel & ~dec
                    if need.any():
                        si, ci = need.nonzero(as_tuple=True)
                        g = eb.rows(si).exact_margin(cc[si, ci])
                        lab = lab.clone()
                        lab[si, ci] = (g > 0).all(-1)
                        item[3] = lab
                        ctr.exact_candidates += int(need.sum())
                        n_exact += need.sum(1)
                    item[2] = dec | sel
                known = known | sel
        else:
            info, proxy = [], torch.zeros(N, C, device=dev)
            undecided = torch.zeros(N, C, dtype=torch.bool, device=dev)
            for name, eb in regions.items():
                f, app = feats[name], eb.applicable[:, None]
                dec, lab, b = self._certify(name, eb, f, ref_c, cc, ctr)
                undecided |= ~dec
                h = _hinge(b, f["m"][:, None], cfg).sum(-1)
                proxy = proxy + cfg.weights[name] * torch.where(app, h, torch.zeros_like(h))
                info.append((name, eb, dec, lab))
            n_und = undecided.sum(1)
            over = n_und > cfg.k_eval
            ctr.overflow += int(over.sum())
            equiv &= ~over
            k = min(cfg.k_eval, C)
            s = torch.where(undecided, d_geo + cfg.lam_b * proxy, torch.full_like(d_geo, float("inf")))
            assert not torch.isnan(s).any(), "NaN in pre-screening score"
            val, idx = s.topk(k, dim=1, largest=False)
            sel = torch.zeros(N, C, dtype=torch.bool, device=dev).scatter_(1, idx, torch.isfinite(val))
            known = ~undecided | sel
            for name, eb, dec, lab in info:
                need = sel & ~dec
                if need.any():
                    si, ci = need.nonzero(as_tuple=True)
                    g = eb.rows(si).exact_margin(cc[si, ci])
                    lab = lab.clone()
                    lab[si, ci] = (g > 0).all(-1)
                    ctr.exact_candidates += int(need.sum())
                    n_exact += need.sum(1)
                flip = (lab != y0[name][:, None]) & eb.applicable[:, None]
                d_sem = d_sem + cfg.weights[name] * flip.float()
        inf = torch.full_like(d_geo, float("inf"))
        j = torch.where(known, d_geo + cfg.lam_s * d_sem + cfg.lam_r * rate, inf)
        ar = torch.arange(N, device=dev)
        if terminal:
            jt = torch.where(known, d_geo + cfg.lam_s * d_sem + cfg.lam_r * self._rate(level, terminal=True), inf)
            jb, jbi = jt.min(1)
            upd = jb < best["j"]
            best["j"] = torch.where(upd, jb, best["j"])
            pad = torch.full((N, L - level), -1, dtype=torch.long, device=dev)
            best["codes"] = torch.where(upd[:, None], torch.cat([ccodes[ar, jbi], pad], 1), best["codes"])
            best["depth"] = torch.where(upd, torch.full_like(best["depth"], level), best["depth"])
            best["recon"] = torch.where(upd[:, None, None], poses[ar, jbi], best["recon"])
        if level >= max_level:
            return None, None, True
        nb = min(cfg.beam, C)
        bidx = j.topk(nb, dim=1, largest=False).indices
        z = cz.gather(1, bidx[..., None].expand(-1, -1, cz.shape[-1]))
        codes = ccodes.gather(1, bidx[..., None].expand(-1, -1, ccodes.shape[-1]))
        return z, codes, False

    def _certify(self, name, eb, f, ref_c, cc, ctr):
        """Certificate (cfg.cert) for all candidates cc (N, C, 32, 2): decided (N, C), certified label, lifted bound.
        Non-applicable rows count as decided (their label never enters D_sem)."""
        cfg, app = self.cfg, eb.applicable[:, None]
        b, valid = certify_elements(ref_c, cc, f, cfg.cert)
        flips_cert = (valid & (b < 0) & (f["q"][:, None] > 0)).any(-1)
        all_cert = valid.all(-1)
        lab = torch.where(all_cert, ((f["q"][:, None] * torch.sign(b)) > 0).all(-1),
                          torch.zeros_like(all_cert)) & ~flips_cert
        dec = all_cert | flips_cert | ~app
        ctr.certified_candidates += int((dec & app).sum())
        return dec, lab, b
