"""RQ2: signed directional sensitivity under equal-norm smooth perturbations (controlled experiment).

For every sample and applicable predicate (dac, red): take the binding elementary predicate (t*, c*) of the expert
trajectory (minimum signed margin, nearest feature an edge interior). Its gradient w.r.t. the 16 position coordinates
is u at pose t*. Project it onto a smooth subspace S (x and y displacement profiles a1 s + a2 s^2 + a3 s^3,
s = t/8, zero at t0; orthonormalised), giving unit direction n_S. Perturbations of equal Euclidean norm alpha:
  toward  = -alpha n_S,  away = +alpha n_S,  tangent = alpha t_S (t_S in S, orthogonal to n_S, closest to the
  boundary tangent direction at t*). Heading is left unchanged (pure translation field).
Trajectory-level labels of the perturbed trajectories are evaluated exactly.

Usage: python experiments/run_directional_sensitivity.py --split test [--workers 8] [--limit-logs N]
Writes outputs/metrics/rq2_directional_<split>.csv (one row per sample x predicate x alpha x direction).
"""
import argparse
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from topoaction.data.dataset import log_path, split_logs  # noqa: E402
from topoaction.semantics.geometry import corners, sample_regions  # noqa: E402

import json as _json
_PRE = _json.loads((ROOT / "outputs/metrics/preregistered_alpha_rho.json").read_text())
ALPHAS = sorted({0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, round(_PRE["dac"]["alpha_median_corner_err_m"], 4),
                 round(_PRE["red"]["alpha_median_corner_err_m"], 4)})
T = 8


def smooth_basis() -> np.ndarray:
    """Orthonormal basis (16, 6) over flattened [x_1..x_8, y_1..y_8]."""
    s = np.arange(1, T + 1) / T
    prof = np.stack([s, s ** 2, s ** 3], axis=1)  # (8, 3)
    B = np.zeros((2 * T, 6))
    B[:T, :3] = prof
    B[T:, 3:] = prof
    q, _ = np.linalg.qr(B)
    return q


BASIS = smooth_basis()


def _directions(t_star: int, u: np.ndarray):
    """Unit toward-normal n_S and tangent t_S in S for gradient u (2,) located at pose t_star."""
    G = np.zeros(2 * T)
    G[t_star], G[T + t_star] = u
    gs = BASIS @ (BASIS.T @ G)
    if np.linalg.norm(gs) < 1e-9:
        return None
    n = gs / np.linalg.norm(gs)
    tan = np.zeros(2 * T)
    tan[t_star], tan[T + t_star] = -u[1], u[0]  # boundary tangent at t*
    ts = BASIS @ (BASIS.T @ tan)
    ts = ts - (ts @ n) * n
    if np.linalg.norm(ts) < 1e-9:
        return None
    return n, ts / np.linalg.norm(ts), float(np.linalg.norm(gs))  # last: |P_S G| (first-order efficiency)


def _label(reg, poses):
    return bool(np.all(reg.exact_margin(corners(poses)) > 0))


def _work(args):
    split, log = args
    rec = pickle.load(open(log_path(split, log), "rb"))
    rows = []
    for k in range(len(rec["token"])):
        fut = rec["future"][k]
        regs = sample_regions(rec, k)
        for name, reg in regs.items():
            if reg is None:
                continue
            P = corners(fut)
            f = reg.features(P)
            s = f["q"] * f["m"]
            t_star, c_star = np.unravel_index(np.argmin(s), s.shape)
            if not f["on_edge"][t_star, c_star]:
                continue
            d = _directions(int(t_star), f["u"][t_star, c_star])
            if d is None:
                continue
            n, ts, eff = d
            y0 = _label(reg, fut)
            base = {"log": log, "k": k, "pred": name, "orig_label": y0, "bind_margin": float(s[t_star, c_star]),
                    "bind_r": float(f["r"][t_star, c_star]), "bind_t": int(t_star), "proj_eff": eff}
            for a in ALPHAS:
                for dname, vec in (("toward", -a * n), ("away", a * n), ("tangent", a * ts)):
                    pert = fut.copy()
                    pert[:, 0] += vec[:T]
                    pert[:, 1] += vec[T:]
                    rows.append({**base, "alpha": a, "dir": dname, "flip": _label(reg, pert) != y0})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit-logs", type=int, default=0)
    args = ap.parse_args()
    logs = split_logs(args.split)
    if args.limit_logs:
        logs = logs[: args.limit_logs]
    rows = []
    with Pool(args.workers) as pool:
        for r in pool.imap_unordered(_work, [(args.split, x) for x in logs]):
            rows.extend(r)
    df = pd.DataFrame(rows)
    out = ROOT / "outputs/metrics" / f"rq2_directional_{args.split}.csv"
    df.to_csv(out, index=False)
    print(out, len(df))
    print(df.groupby(["pred", "alpha", "dir"]).flip.mean().unstack("dir").round(4).to_string())


if __name__ == "__main__":
    main()
