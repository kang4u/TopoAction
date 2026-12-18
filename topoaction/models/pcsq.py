"""P-CSQ (Path-level Counterfactual Semantic Quantization) and Stage-2 semantic-aware tokenizer training losses.

Stage 2 replaces the EMA codebook updates of Stage 1 by gradient-trained codebooks (VQ-VAE dictionary loss +
commitment), so that path-level losses reach the codebooks, the decoder (through candidate reconstructions) and the
encoder (through latent matching and the straight-through reconstruction).

For a counterfactual pair (tau_i, tau_j) of the same scene with conflicting labels:
  Pi_ij      = Pi_i U Pi_j: final top-M paths of a geometric beam search for each member (duplicates removed),
               the SAME candidate set for both members (spec §9.2)
  A_i(pi)    = D_geo(G(z_pi), tau_i) + lam_sb * D_SB(G(z_pi); tau_i) + lam_lat * ||E(tau_i) - z_pi||^2 / D
  p_i        = softmax(-A_i / T) over Pi_ij
  P_alias    = sum_pi p_i(pi) p_j(pi)
  L_P-CSQ    = -mean log(max(1 - P_alias, eps))
  L_SB       = sum_pi p_i(pi) D_SB(pi; tau_i), averaged over pair members
D_SB = sum_elements [(kappa m - b)/sigma]_+^2 with the lifted signed bound b = m + u.(p_pi - p_i) at the member's
own reference features (label preservation for both members).
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from topoaction.search.torch_geometry import corners_t


class GradCodebooks(nn.Module):
    """Gradient-trained copies of the EMA codebooks of a Stage-1 tokenizer."""

    def __init__(self, model):
        super().__init__()
        self.embed = nn.ParameterList(nn.Parameter(cb.embed.detach().clone()) for cb in model.codebooks)

    @torch.no_grad()
    def write_back(self, model) -> None:
        for p, cb in zip(self.embed, model.codebooks):
            cb.embed.copy_(p)

    def latent(self, codes: torch.Tensor) -> torch.Tensor:
        """codes (..., d) -> sum of codewords (..., D) (differentiable w.r.t. codewords)."""
        z = 0
        for lv in range(codes.shape[-1]):
            z = z + self.embed[lv][codes[..., lv]]
        return z


def rvq_forward(model, cbs: GradCodebooks, traj: torch.Tensor, depth: torch.Tensor, beta: float):
    """Greedy residual quantization with gradient codebooks; returns ST reconstruction and VQ loss."""
    z_e = model.encode_latent(traj)
    r, z_q = z_e, torch.zeros_like(z_e)
    vq = z_e.new_zeros(())
    n = len(z_e)
    for lv, emb in enumerate(cbs.embed):
        active = (lv < depth).float()[:, None]
        with torch.no_grad():
            d = r.pow(2).sum(-1, keepdim=True) - 2 * r @ emb.t() + emb.pow(2).sum(-1)[None]
            idx = d.argmin(-1)
        q = emb[idx]
        vq = vq + ((((r.detach() - q) ** 2).sum(-1) + beta * ((r - q.detach()) ** 2).sum(-1)) * active[:, 0]).sum() / n
        z_q = z_q + q * active
        r = r - q.detach() * active
    z_st = z_e + (z_q - z_e).detach()
    # codebook gradient also from reconstruction: route the quantized latent through the decoder for active levels
    recon = model.decode_latent(z_st + (z_q - z_q.detach()))
    return recon, vq, z_e


@torch.no_grad()
def topm_paths(model, cbs: GradCodebooks, traj: torch.Tensor, depth: int, beam: int) -> torch.Tensor:
    """Geometric beam search (corner MSE), returns final top-`beam` code paths (N, beam, depth)."""
    N = len(traj)
    ref = corners_t(traj).reshape(N, 1, 32, 2)
    codes = torch.zeros(N, 1, 0, dtype=torch.long, device=traj.device)
    z = torch.zeros(N, 1, model.cfg.latent, device=traj.device)
    for lv in range(depth):
        emb = cbs.embed[lv]
        K = emb.shape[0]
        cz = (z[:, :, None] + emb[None, None]).reshape(N, -1, emb.shape[1])
        cc = torch.cat([codes[:, :, None].expand(-1, -1, K, -1).reshape(N, codes.shape[1] * K, lv),
                        torch.arange(K, device=traj.device).repeat(codes.shape[1])[None, :, None].expand(N, -1, 1)], -1)
        d = (corners_t(model.decode_latent(cz)).reshape(N, -1, 32, 2) - ref).pow(2).sum(-1).mean(-1)
        keep = d.topk(min(beam, d.shape[1]), dim=1, largest=False).indices
        z = cz.gather(1, keep[..., None].expand(-1, -1, cz.shape[-1]))
        codes = cc.gather(1, keep[..., None].expand(-1, -1, cc.shape[-1]))
    return codes


def shared_candidates(ci: torch.Tensor, cj: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Union of two path sets (N, M, d) -> (N, 2M, d) and a validity mask removing duplicates of the second set."""
    allc = torch.cat([ci, cj], 1)
    dup = (cj[:, :, None, :] == ci[:, None, :, :]).all(-1).any(-1)  # (N, M): path of j already in i
    valid = torch.cat([torch.ones_like(dup), ~dup], 1)
    return allc, valid


def signed_hinge(cand_c: torch.Tensor, ref_c: torch.Tensor, feat: Dict[str, torch.Tensor], sigma: float,
                 kappa: float = 0.0) -> torch.Tensor:
    """cand_c (N, P, 32, 2), ref_c (N, 32, 2), feat m/u (N, 32[, 2]) -> D_SB (N, P)."""
    b = feat["m"][:, None] + (feat["u"][:, None] * (cand_c - ref_c[:, None])).sum(-1)
    return (((kappa * feat["m"][:, None] - b) / sigma).clamp_min(0) ** 2).sum(-1)


def pcsq_losses(model, cbs: GradCodebooks, ti: torch.Tensor, tj: torch.Tensor, fi: Dict[str, torch.Tensor],
                fj: Dict[str, torch.Tensor], depth: int, beam: int, temp: float, lam_sb: float, lam_lat: float,
                sigma: float, kappa: float = 0.0, eps: float = 1e-4):
    """Returns dict(pcsq, sb, p_alias (N,), hard_alias (N,) bool: same argmin path)."""
    paths, valid = shared_candidates(topm_paths(model, cbs, ti, depth, beam), topm_paths(model, cbs, tj, depth, beam))
    z = cbs.latent(paths)  # (N, P, D)
    recon = model.decode_latent(z)  # (N, P, 8, 3)
    cc = corners_t(recon).reshape(len(ti), paths.shape[1], 32, 2)
    out = {}
    logp, sb = [], []
    for t, f in ((ti, fi), (tj, fj)):
        ref = corners_t(t).reshape(len(t), 32, 2)
        geo = (cc - ref[:, None]).pow(2).sum(-1).mean(-1)
        h = signed_hinge(cc, ref, f, sigma, kappa)
        lat = (model.encode_latent(t)[:, None] - z).pow(2).mean(-1)
        A = geo + lam_sb * h + lam_lat * lat
        A = torch.where(valid, A, torch.full_like(A, float("inf")))
        lp = F.log_softmax(-A / temp, dim=1)
        logp.append(lp)
        sb.append((lp.exp() * torch.where(valid, h, torch.zeros_like(h))).sum(1))
    p_alias = (logp[0].exp() * logp[1].exp()).sum(1)
    out["p_alias"] = p_alias
    out["pcsq"] = -torch.log((1 - p_alias).clamp_min(eps)).mean()
    out["sb"] = 0.5 * (sb[0] + sb[1]).mean()
    out["hard_alias"] = logp[0].argmax(1) == logp[1].argmax(1)
    return out
