"""Official NAVSIM v1.1 PDM scoring of arbitrary 4 s trajectories on the navtest metric caches.

Input: an .npz with `token` (N,) and `traj` (N, 8, 3) (rear-axle poses at 0.5 s in the t0 ego frame).
Each trajectory is scored exactly as navsim.evaluate.pdm_score (LQR-tracked 10 Hz simulation, PDM scorer, default
PDMScorerConfig) against the token's metric cache; nothing is re-implemented.
Usage: python scripts/score_official.py --traj outputs/downstream/oracle_rvq_d2_s42.npz [--workers 8]
Writes <traj>.pdms.csv with token, nc, dac, ddc, ttc, ep, comfort, pdms and prints the means.
"""
import argparse
import lzma
import os
import pickle
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CACHE = Path(os.environ.get("NAVSIM_EXP_ROOT", "data/navsim/exp")) / "metric_cache" / "navtest"


def _work(items):
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer, PDMScorerConfig
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator

    sampling = TrajectorySampling(num_poses=40, interval_length=0.1)
    simulator, scorer = PDMSimulator(sampling), PDMScorer(sampling, PDMScorerConfig())
    rows = []
    for token, path, traj in items:
        with lzma.open(path, "rb") as f:
            mc = pickle.load(f)
        r = pdm_score(mc, Trajectory(traj.astype(np.float32), TrajectorySampling(num_poses=8, interval_length=0.5)),
                      sampling, simulator, scorer)
        rows.append({"token": token, "nc": r.no_at_fault_collisions, "dac": r.drivable_area_compliance,
                     "ddc": r.driving_direction_compliance, "ttc": r.time_to_collision_within_bound,
                     "ep": r.ego_progress, "comfort": r.comfort, "pdms": r.score})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    d = np.load(args.traj, allow_pickle=False)
    paths = {p.parent.name: str(p) for p in CACHE.glob("*/*/*/metric_cache.pkl")}
    by_log = defaultdict(list)
    missing = 0
    for tok, tr in zip(d["token"], d["traj"]):
        p = paths.get(str(tok))
        if p is None:
            missing += 1
            continue
        by_log[Path(p).parts[-4]].append((str(tok), p, tr))
    chunks = []
    for items in by_log.values():
        for s in range(0, len(items), 64):
            chunks.append(items[s:s + 64])
    rows = []
    with Pool(args.workers) as pool:
        for r in pool.imap_unordered(_work, chunks):
            rows.extend(r)
    df = pd.DataFrame(rows).sort_values("token")
    out = Path(args.traj).with_suffix(".pdms.csv")
    df.to_csv(out, index=False)
    print(f"{out}: n={len(df)} missing_cache={missing}")
    print(df[["nc", "dac", "ddc", "ttc", "ep", "comfort", "pdms"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
