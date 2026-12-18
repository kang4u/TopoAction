"""Per-sample semantic statistics of expert (GT) trajectories for one exported split.

Usage: python scripts/semantic_stats.py --split navtest [--workers 8] [--limit N]
Writes outputs/metrics/semantics_<split>.csv (one row per sample).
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

from topoaction.semantics.geometry import corners, sample_regions  # noqa: E402


def _pred_row(prefix, reg, P):
    if reg is None:
        return {f"{prefix}_applicable": False}
    f = reg.features(P)  # (8, 4)
    s = f["q"] * f["m"]  # signed margin, positive = compliant
    k = np.unravel_index(np.argmin(s), s.shape)
    return {
        f"{prefix}_applicable": True,
        f"{prefix}_label": bool(np.all(s > 0)),
        f"{prefix}_min_margin": float(s[k]),
        f"{prefix}_bind_t": int(k[0]),
        f"{prefix}_bind_corner": int(k[1]),
        f"{prefix}_bind_on_edge": bool(f["on_edge"][k]),
        f"{prefix}_bind_r": float(f["r"][k]),
        f"{prefix}_frac_on_edge": float(f["on_edge"].mean()),
    }


def _work(path):
    rec = pickle.load(open(path, "rb"))
    rows = []
    for k in range(len(rec["token"])):
        regs = sample_regions(rec, k)
        P = corners(rec["future"][k])
        row = {
            "log": rec["log_name"], "city": rec["city"], "token": rec["token"][k], "frame_idx": int(rec["frame_idx"][k]),
            "v0": float(np.hypot(*rec["v0"][k])), "n_red_raw": len(rec["red_wkb"][k]),
            "path_len": float(np.linalg.norm(np.diff(np.vstack([[0, 0], rec["future"][k][:, :2]]), axis=0), axis=1).sum()),
        }
        row.update(_pred_row("dac", regs["dac"], P))
        row.update(_pred_row("red", regs["red"], P))
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    files = sorted((ROOT / "data/processed/navsim" / args.split).glob("*.pkl"))
    if args.limit:
        files = files[: args.limit]
    rows = []
    with Pool(args.workers) as pool:
        for r in pool.imap_unordered(_work, [str(f) for f in files]):
            rows.extend(r)
    df = pd.DataFrame(rows)
    out = ROOT / "outputs/metrics" / f"semantics_{args.split}.csv"
    df.to_csv(out, index=False)
    print(out, len(df))


if __name__ == "__main__":
    main()
