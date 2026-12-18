"""Export trajectories + DAC/red-light semantics for the official navtest metric-cache tokens (D30).

Usage: python scripts/export_official_test.py [--workers 4]
Writes data/processed/navsim/test_official/<log>.pkl (export_log format, t0 = official token frames) and
data/processed/bundle_test_official.pkl (bundle format: future, dac_segs, red_segs, token, log).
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

from topoaction.data.navsim_export import ExportConfig, export_log  # noqa: E402
from topoaction.semantics.geometry import boundary_segments, sample_regions  # noqa: E402

LOG_ROOT = Path(os.environ.get("OPENSCENE_DATA_ROOT", "data/navsim/openscene")) / "navsim_logs" / "test"
CACHE = Path(os.environ.get("NAVSIM_EXP_ROOT", "data/navsim/exp")) / "metric_cache" / "navtest"
OUT = ROOT / "data/processed/navsim/test_official"


def _work(args):
    path, toks = args
    out = OUT / f"{path.stem}.pkl"
    if not out.exists():
        frames = pickle.load(open(path, "rb"))
        sel = [i for i, f in enumerate(frames) if f["token"] in toks]
        rec = export_log(path, ExportConfig(map_root=os.environ.get("NUPLAN_MAPS_ROOT", "data/navsim/maps")), frame_sel=sel)
        pickle.dump(rec, open(out, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
    rec = pickle.load(open(out, "rb"))
    rows = []
    for k in range(len(rec["token"])):
        regs = sample_regions(rec, k)
        rows.append((rec["token"][k], path.stem, rec["future"][k].astype(np.float32),
                     boundary_segments(regs["dac"].geom).astype(np.float32),
                     boundary_segments(regs["red"].geom).astype(np.float32) if regs["red"] is not None else None))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    want = {}
    for p in CACHE.glob("*/*/*/metric_cache.pkl"):
        want.setdefault(p.parents[2].name, set()).add(p.parent.name)
    jobs = [(p, want[p.stem]) for p in sorted(LOG_ROOT.rglob("*.pkl")) if p.stem in want]
    rows = []
    with Pool(args.workers) as pool:
        for r in pool.imap_unordered(_work, jobs):
            rows.extend(r)
    rows.sort(key=lambda r: r[0])
    bundle = {"split": "test_official", "token": [r[0] for r in rows], "log": [r[1] for r in rows],
              "future": np.stack([r[2] for r in rows]), "dac_segs": [r[3] for r in rows],
              "red_segs": [r[4] for r in rows], "idx": np.arange(len(rows))}
    pickle.dump(bundle, open(ROOT / "data/processed/bundle_test_official.pkl", "wb"), protocol=pickle.HIGHEST_PROTOCOL)
    n_tok = sum(len(v) for v in want.values())
    print("official tokens", n_tok, "exported", len(rows), "red applicable", sum(r[4] is not None for r in rows))


if __name__ == "__main__":
    main()
