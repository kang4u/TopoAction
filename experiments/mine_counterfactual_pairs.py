"""Counterfactual pair mining (spec §9.1, D27): same scene, geometrically close, semantically conflicting, feasible.

For every sample and applicable predicate (dac, red): binding elementary predicate (t*, c*) of the expert trajectory
(nearest feature an edge interior), smooth toward-boundary direction n_S of RQ2 (x/y cubic profiles, zero at t0).
  1. alpha* = smallest alpha in (0, ALPHA_MAX] with label(tau - alpha n_S) != label(tau) (bisection, exact labels);
  2. two counterfactuals: "mirror" tau_cf = tau - 2 alpha* n_S (the binding element is reflected across the boundary,
     so both members keep comparable margins; requires 2 alpha* <= ALPHA_MAX; main variant) and "min"
     tau_cf = tau - (alpha* + CLEAR) n_S (boundary-tight variant). Headings re-derived from the perturbed path tangent
     (kinematic consistency); if the heading update undoes the flip, alpha grows in 0.05 m steps up to ALPHA_MAX;
  3. feasibility: speed, longitudinal/lateral acceleration, yaw rate and yaw acceleration from finite differences on
     [t0, 0.5 s, ..., 4 s]; the counterfactual may not violate an official NAVSIM/nuPlan comfort bound
     (pdm_comfort_metrics.py: lat 4.89 m/s^2, lon [-4.05, 2.40] m/s^2, yaw rate 0.95 rad/s, yaw accel 1.93 rad/s^2)
     that the expert satisfies.
Stores both trajectories and the certificate features of the predicate at both references (for P-CSQ losses).

Usage: python experiments/mine_counterfactual_pairs.py --split test [--workers 6] [--limit-logs N]
Writes data/processed/cf_pairs_<split>.pkl (mirror), cf_pairs_min_<split>.pkl (min) and
outputs/metrics/cf_pairs_<split>_summary.json.
"""
import argparse
import json
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from experiments.run_directional_sensitivity import _directions  # noqa: E402
from topoaction.data.dataset import log_path, split_logs  # noqa: E402
from topoaction.semantics.geometry import corners, sample_regions  # noqa: E402

T, DT = 8, 0.5
ALPHA_MAX, CLEAR = 1.0, 0.02
COMFORT = {"lat_acc": 4.89, "lon_acc_max": 2.40, "lon_acc_min": -4.05, "yaw_rate": 0.95, "yaw_acc": 1.93}


def kinematics(poses: np.ndarray, v0: float):
    """poses (8, 3) in the t0 ego frame; t0 pose = (0, 0, 0) with speed v0. Finite differences on the 0.5 s grid."""
    P = np.vstack([[0.0, 0.0, 0.0], poses])
    d = np.diff(P[:, :2], axis=0)
    v = np.linalg.norm(d, axis=1) / DT  # (8,)
    vv = np.concatenate([[v0], v])
    lon_acc = np.diff(vv) / DT
    yaw = np.unwrap(P[:, 2])
    yaw_rate = np.diff(yaw) / DT
    yaw_acc = np.diff(np.concatenate([[0.0], yaw_rate])) / DT
    lat_acc = v * yaw_rate
    return {"speed": v, "lon_acc": lon_acc, "lat_acc": lat_acc, "yaw_rate": yaw_rate, "yaw_acc": yaw_acc}


def comfort_ok(k):
    return {"lat_acc": bool(np.all(np.abs(k["lat_acc"]) <= COMFORT["lat_acc"])),
            "lon_acc": bool(np.all((k["lon_acc"] <= COMFORT["lon_acc_max"]) & (k["lon_acc"] >= COMFORT["lon_acc_min"]))),
            "yaw_rate": bool(np.all(np.abs(k["yaw_rate"]) <= COMFORT["yaw_rate"])),
            "yaw_acc": bool(np.all(np.abs(k["yaw_acc"]) <= COMFORT["yaw_acc"]))}


def perturb(fut: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """Translate positions by vec (16,) and re-derive headings from the path tangent where the ego moves."""
    out = fut.copy()
    out[:, 0] += vec[:T]
    out[:, 1] += vec[T:]

    def tangent(p):
        Q = np.vstack([[0.0, 0.0], p[:, :2]])
        nxt = np.vstack([Q[2:], Q[-1:]])  # central differences, backward at the end
        prv = Q[:-1]
        dd = nxt - prv
        return np.arctan2(dd[:, 1], dd[:, 0]), np.linalg.norm(dd, axis=1)

    a0, n0 = tangent(fut)
    a1, _ = tangent(out)
    dpsi = np.angle(np.exp(1j * (a1 - a0)))
    out[:, 2] = fut[:, 2] + np.where(n0 > 0.5, dpsi, 0.0)
    return out


def _label(reg, poses):
    return bool(np.all(reg.exact_margin(corners(poses)) > 0))


def _work(args):
    split, log = args
    rec = pickle.load(open(log_path(split, log), "rb"))
    out = []
    for k in range(len(rec["token"])):
        fut, v0 = rec["future"][k], float(np.linalg.norm(rec["v0"][k]))
        regs = sample_regions(rec, k)
        for name, reg in regs.items():
            if reg is None:
                continue
            P = corners(fut)
            f = reg.features(P)
            s = f["q"] * f["m"]
            t_star, c_star = np.unravel_index(np.argmin(s), s.shape)
            row = {"log": log, "k": k, "pred": name, "status": "", "variant": "both"}
            if not f["on_edge"][t_star, c_star]:
                out.append({**row, "status": "nonsmooth_binding"}); continue
            d = _directions(int(t_star), f["u"][t_star, c_star])
            if d is None:
                out.append({**row, "status": "degenerate_direction"}); continue
            n = d[0]
            y0 = _label(reg, fut)
            pure = lambda a: fut + np.stack([-a * n[:T], -a * n[T:], np.zeros(T)], 1)  # noqa: E731
            if _label(reg, pure(ALPHA_MAX)) == y0:
                out.append({**row, "status": "no_flip_within_cap"}); continue
            lo, hi = 0.0, ALPHA_MAX
            for _ in range(14):
                mid = 0.5 * (lo + hi)
                lo, hi = (lo, mid) if _label(reg, pure(mid)) != y0 else (mid, hi)
            a_star = hi
            for variant, a in (("min", min(ALPHA_MAX, a_star + CLEAR)), ("mirror", 2 * a_star)):
                vrow = {**row, "variant": variant}
                if a > ALPHA_MAX:
                    out.append({**vrow, "status": "mirror_beyond_cap"}); continue
                cf = perturb(fut, -a * n)
                while _label(reg, cf) == y0 and a < ALPHA_MAX:
                    a = min(ALPHA_MAX, a + 0.05)
                    cf = perturb(fut, -a * n)
                if _label(reg, cf) == y0:
                    out.append({**vrow, "status": "heading_undoes_flip"}); continue
                ke, kc = comfort_ok(kinematics(fut, v0)), comfort_ok(kinematics(cf, v0))
                new_violation = any(ke[m] and not kc[m] for m in ke)
                Pc = corners(cf)
                fc = reg.features(Pc)
                sc = (fc["q"] * fc["m"]).min()
                out.append({**vrow, "status": "infeasible" if new_violation else "ok", "y0": y0, "y_cf": not y0,
                            "alpha_star": a_star, "alpha": a, "bind_margin": float(s[t_star, c_star]),
                            "cf_bind_margin": float(sc),
                            "corner_rms": float(np.sqrt(((Pc - P) ** 2).sum(-1).mean())),
                            "max_corner_dev": float(np.sqrt(((Pc - P) ** 2).sum(-1)).max()),
                            "traj": fut.astype(np.float32), "traj_cf": cf.astype(np.float32),
                            "feat": {kk: np.asarray(vv, np.float32) for kk, vv in f.items()},
                            "feat_cf": {kk: np.asarray(vv, np.float32) for kk, vv in fc.items()},
                            "comfort_expert": ke, "comfort_cf": kc})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit-logs", type=int, default=0)
    args = ap.parse_args()
    logs = split_logs(args.split)
    if args.limit_logs:
        logs = logs[: args.limit_logs]
    rows = []
    with Pool(args.workers) as pool:
        for r in pool.imap_unordered(_work, [(args.split, x) for x in logs]):
            rows.extend(r)
    status = {}
    for r in rows:
        key = f"{r['variant']}:{r['pred']}:{r['status']}"
        status[key] = status.get(key, 0) + 1
    summ = {"split": args.split, "n_logs": len(logs), "status_counts": status}
    for variant, fname in (("mirror", f"cf_pairs_{args.split}.pkl"), ("min", f"cf_pairs_min_{args.split}.pkl")):
        pairs = [r for r in rows if r["status"] == "ok" and r["variant"] == variant]
        summ[variant] = {"n_pairs": len(pairs)}
        for pred in ("dac", "red"):
            p = [r for r in pairs if r["pred"] == pred]
            if p:
                a = np.array([r["alpha"] for r in p]); c = np.array([r["corner_rms"] for r in p])
                m0 = np.array([r["bind_margin"] for r in p]); m1 = np.array([r["cf_bind_margin"] for r in p])
                summ[variant][pred] = {
                    "n": len(p), "frac_y0_true": float(np.mean([r["y0"] for r in p])),
                    "alpha_median": float(np.median(a)), "alpha_p90": float(np.quantile(a, .9)),
                    "corner_rms_median": float(np.median(c)), "corner_rms_p90": float(np.quantile(c, .9)),
                    "abs_margin_expert_median": float(np.median(np.abs(m0))),
                    "abs_margin_cf_median": float(np.median(np.abs(m1)))}
        pickle.dump(pairs, open(ROOT / "data/processed" / fname, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
    (ROOT / "outputs/metrics" / f"cf_pairs_{args.split}_summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
