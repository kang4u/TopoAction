"""Pre-extract boundary segments of the applicable regions for (a subset of) a split.

Usage: python scripts/build_bundle.py --split val [--n 4000] [--seed 0] [--workers 8]
Writes data/processed/bundle_<split>_<n|all>.pkl with: idx (into load_arrays(split)), future (N,8,3),
dac_segs (list of (E,2,2) float32), red_segs (list of (E,2,2) float32 or None), log_id, city_id.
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

from topoaction.data.dataset import load_arrays, log_path, split_logs  # noqa: E402
from topoaction.semantics.geometry import boundary_segments, sample_regions  # noqa: E402


def _work(args):
    split, log, ks = args
    rec = pickle.load(open(log_path(split, log), "rb"))
    out = []
    for k in ks:
        regs = sample_regions(rec, int(k))
        dac = boundary_segments(regs["dac"].geom).astype(np.float32)
        red = boundary_segments(regs["red"].geom).astype(np.float32) if regs["red"] is not None else None
        out.append((dac, red))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    arr = load_arrays(args.split)
    N = len(arr["future"])
    idx = np.arange(N) if not args.n else np.sort(np.random.default_rng(args.seed).choice(N, args.n, replace=False))
    logs = split_logs(args.split)
    jobs, order = [], []
    for li in np.unique(arr["log_id"][idx]):
        sel = idx[arr["log_id"][idx] == li]
        jobs.append((args.split, logs[li], arr["sample_k"][sel]))
        order.append(sel)
    res = {}
    with Pool(args.workers) as pool:
        for sel, segs in zip(order, pool.imap(_work, jobs)):
            for i, s in zip(sel, segs):
                res[int(i)] = s
    bundle = {
        "split": args.split, "idx": idx, "future": arr["future"][idx], "log_id": arr["log_id"][idx],
        "city_id": arr["city_id"][idx], "dac_segs": [res[int(i)][0] for i in idx],
        "red_segs": [res[int(i)][1] for i in idx],
    }
    out = ROOT / "data/processed" / f"bundle_{args.split}_{args.n or 'all'}.pkl"
    pickle.dump(bundle, open(out, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
    print(out, len(idx), "red applicable", sum(r is not None for r in bundle["red_segs"]))


if __name__ == "__main__":
    main()
