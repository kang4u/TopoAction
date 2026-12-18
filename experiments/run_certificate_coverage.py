"""Certificate experiment (spec §10.3, D24): strict coverage and soundness of boundary certificates on real candidates.

Candidates = greedy RVQ reconstructions of every test trajectory at depth 1..4 (the natural tokenization errors).
Per elementary predicate (pose t, corner c) relative to the expert reference, a certificate either decides
"same side" / "flipped" or abstains; abstentions fall back to the exact predicate check.
  corner_lip   ||dp|| < m                                   -> same side            (global, no domain)
  pose_iso     m - (|dxy| + ||o_c|| |dtheta|) > 0           -> same side            (global, no domain)
  taylor2      in domain: taylor1 -/+ 0.5 ||o_c|| dtheta^2 -> same / flipped       (signed Taylor + Hessian bound)
  lifted       in domain: sign(m + u.dp)                    -> same / flipped       (corner-space affine, exact)
  union        lifted or corner_lip
Domain = reference nearest feature is an edge interior (smooth) and the corner move stays within r.
Empirical proxies (not certificates; reported separately): sign of taylor1 / lifted / symmetric everywhere.
Every certified decision is checked against the exact signed margin; any disagreement is counted as an error.

Usage: python experiments/run_certificate_coverage.py [--seeds 42,123,2026] [--limit 0]
Writes outputs/metrics/cert_coverage_test.csv (one row per seed x depth x predicate x certificate).
"""
import argparse
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from experiments.run_sbrq_comparison import load_model  # noqa: E402
from topoaction.search.torch_geometry import (CERT_TOL, EdgeBatch, certify_elements, corners_t,  # noqa: E402
                                              pose_bound)
from topoaction.semantics.geometry import CORNER_NORMS  # noqa: E402

CERTS = ("corner_lip", "pose_iso", "taylor2", "lifted", "union")
PROXIES = ("taylor1_sign", "lifted_sign", "symmetric_sign")


def element_decisions(traj, recon, ref_c, f):
    """Return dict cert -> (same (N,32) bool, flip (N,32) bool), proxies -> predicted-same (N,32), plus aux."""
    N = len(traj)
    cand_c = corners_t(recon).reshape(N, 1, 32, 2)
    dp = (cand_c[:, 0] - ref_c)
    dpn = dp.norm(dim=-1)
    m, r, on_edge = f["m"], f["r"], f["on_edge"]
    norms = torch.as_tensor(CORNER_NORMS, dtype=traj.dtype, device=traj.device).repeat(8)  # (32,)
    dxy = (recon[..., :2] - traj[..., :2]).norm(dim=-1).repeat_interleave(4, -1)  # (N, 32)
    d = recon[..., 2] - traj[..., 2]
    dth = torch.atan2(torch.sin(d), torch.cos(d)).abs().repeat_interleave(4, -1)
    move = dxy + norms * dth
    out = {}
    # every certificate uses the 1 mm floating-point guard band of the search (D33)
    far = m > CERT_TOL
    b_l, valid_l = certify_elements(ref_c, cand_c, f, "lifted")
    b_l, valid_l = b_l[:, 0], valid_l[:, 0]
    out["lifted"] = (valid_l & (b_l > 0), valid_l & (b_l < 0))
    lip = certify_elements(ref_c, cand_c, f, "lipschitz")[1][:, 0]
    out["corner_lip"] = (lip, torch.zeros_like(lip))
    iso = ((m - move) > CERT_TOL) & far
    out["pose_iso"] = (iso, torch.zeros_like(iso))
    t1 = pose_bound(traj, recon[:, None], f, "taylor1")[:, 0]
    half = 0.5 * norms * dth ** 2
    dom = (move < r) & on_edge & far
    out["taylor2"] = (dom & (t1 - half > CERT_TOL), dom & (t1 + half < -CERT_TOL))
    out["union"] = (out["lifted"][0] | lip, out["lifted"][1])
    lin = (f["u"] * dp).sum(-1)
    prox = {"taylor1_sign": t1 > 0, "lifted_sign": b_l > 0, "symmetric_sign": (m - lin.abs()) > 0}
    return out, prox, {"nonsmooth": ~on_edge, "out_of_domain": on_edge & ~(dpn < r)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="data/processed/bundle_test_all.pkl")
    ap.add_argument("--seeds", default="42,123,2026")
    ap.add_argument("--depths", default="1,2,3,4")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="test")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bd = pickle.load(open(ROOT / args.bundle, "rb"))
    n = len(bd["idx"]) if not args.limit else min(args.limit, len(bd["idx"]))
    depths = [int(x) for x in args.depths.split(",")]
    acc = {}

    def add(key, **kv):
        a = acc.setdefault(key, {})
        for k, v in kv.items():
            a[k] = a.get(k, 0) + int(v)

    for seed in [int(s) for s in args.seeds.split(",")]:
        model = load_model(ROOT / f"checkpoints/rvq_K256_L4_s{seed}/best.pt", dev)
        L = model.cfg.levels
        for s in range(0, n, args.batch):
            e = min(n, s + args.batch)
            traj = torch.as_tensor(bd["future"][s:e], device=dev)
            regions = {"dac": EdgeBatch(None, True, dev, segments=bd["dac_segs"][s:e]),
                       "red": EdgeBatch(None, False, dev, segments=bd["red_segs"][s:e])}
            ref_c = corners_t(traj).reshape(len(traj), 32, 2)
            feats = {k: eb.features(ref_c) for k, eb in regions.items()}
            with torch.no_grad():
                for depth in depths:
                    codes = model.greedy_encode(traj, depth)
                    z = model.codes_to_latent(torch.nn.functional.pad(codes, (0, L - depth), value=0),
                                              torch.full((len(traj),), depth, device=dev))
                    recon = model.decode_latent(z)
                    for name, eb in regions.items():
                        app = eb.applicable
                        if not app.any():
                            continue
                        f = {k: v[app] for k, v in feats[name].items()}
                        tr, rc, rf = traj[app], recon[app], ref_c[app]
                        g = eb.rows(app.nonzero()[:, 0]).exact_margin(corners_t(rc).reshape(len(rc), 32, 2))
                        same_ex = (f["q"] * g) > 0  # element keeps the reference side
                        y0 = (f["q"] > 0).all(-1)
                        y = (g > 0).all(-1)
                        dec, prox, aux = element_decisions(tr, rc, rf, f)
                        key0 = (seed, depth, name)
                        base = dict(n_traj=len(tr), n_elem=same_ex.numel(), elem_flip_exact=(~same_ex).sum(),
                                    traj_flip_exact=(y != y0).sum(), traj_unsafe_exact=(y0 & ~y).sum(),
                                    elem_nonsmooth=aux["nonsmooth"].sum(), elem_out_of_domain=aux["out_of_domain"].sum())
                        for cert, (cs, cf) in dec.items():
                            decided = cs | cf
                            # trajectory decided: all elements decided, or an originally compliant element flips
                            certflip_viol = (cf & (f["q"] > 0)).any(-1)
                            all_dec = decided.all(-1)
                            lab = torch.where(all_dec, (torch.where(cs, f["q"], -f["q"]) > 0).all(-1),
                                              torch.zeros_like(all_dec)) & ~certflip_viol
                            tdec = all_dec | certflip_viol
                            add(key0 + (cert,), **base,
                                elem_cert_same=cs.sum(), elem_cert_flip=cf.sum(),
                                elem_err=((cs & ~same_ex) | (cf & same_ex)).sum(),
                                traj_decided=tdec.sum(), traj_err=(tdec & (lab != y)).sum(),
                                traj_cert_violation=(tdec & ~lab & y0).sum(),
                                traj_cert_flip=(tdec & (lab != y0)).sum())
                        for p, ps in prox.items():
                            add(key0 + (p,), **base, elem_cert_same=ps.sum(), elem_cert_flip=(~ps).sum(),
                                elem_err=(ps != same_ex).sum(), traj_decided=len(tr),
                                traj_err=(((f["q"] * torch.where(ps, 1.0, -1.0)) > 0).all(-1) != y).sum(),
                                traj_cert_violation=0, traj_cert_flip=0)
            print(f"seed {seed} {e}/{n}", flush=True)
    rows = [dict(seed=k[0], depth=k[1], pred=k[2], cert=k[3], **v) for k, v in acc.items()]
    df = pd.DataFrame(rows)
    # base counts were added once per certificate key, so they are already per-key totals
    df["elem_coverage"] = (df.elem_cert_same + df.elem_cert_flip) / df.n_elem
    df["traj_coverage"] = df.traj_decided / df.n_traj
    df["unsafe_certified_frac"] = df.traj_cert_violation / df.traj_unsafe_exact.clip(lower=1)
    out = ROOT / "outputs/metrics" / f"cert_coverage_{args.tag}.csv"
    df.to_csv(out, index=False)
    pd.set_option("display.width", 250)
    g = df.groupby(["pred", "depth", "cert"])[["n_traj", "elem_coverage", "traj_coverage", "elem_err", "traj_err",
                                               "traj_cert_violation", "traj_unsafe_exact"]]
    print(g.agg({"n_traj": "sum", "elem_coverage": "mean", "traj_coverage": "mean", "elem_err": "sum",
                 "traj_err": "sum", "traj_cert_violation": "sum", "traj_unsafe_exact": "sum"}).to_string(
        float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
