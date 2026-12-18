"""Validate TopoAction's DAC predicate against the official NAVSIM v1.1 PDM scorer on navtest human trajectories.

Three checks per metric-cache token:
  G  geometry: our drivable union vs the union of the official drivable_area_map polygons (DAC layer types)
  B  implementation: our corner predicate on the *officially simulated* states vs official DAC
  A  definition gap: our corner predicate on the raw 8 poses vs official DAC
Usage: python scripts/validate_dac_official.py --n 3000 [--workers 6]
Writes outputs/metrics/dac_validation_navtest.csv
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
from shapely.ops import unary_union  # noqa: E402

CACHE = Path(os.environ.get("NAVSIM_EXP_ROOT", "data/navsim/exp")) / "metric_cache" / "navtest"
LOGS = Path(os.environ.get("OPENSCENE_DATA_ROOT", "data/navsim/openscene")) / "navsim_logs" / "test"
MAP_ROOT = os.environ.get("NUPLAN_MAPS_ROOT", "data/navsim/maps")


SHIFT = 0.0  # lateral drift at the horizon end (m); 0 = human trajectory


def _work(item):
    from nuplan.common.actor_state.state_representation import StateSE2
    from nuplan.common.maps.maps_datatypes import SemanticMapLayer
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer, PDMScorerConfig
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_geometry_utils import (
        convert_absolute_to_relative_se2_array,
    )
    from topoaction.data.navsim_export import _drivable_union, _map_api, global_pose, to_local_geometry
    from topoaction.semantics.geometry import Region, corners

    log_name, entries = item
    frames = pickle.load(open(next(LOGS.rglob(f"{log_name}.pkl")), "rb"))
    tok2idx = {f["token"]: i for i, f in enumerate(frames)}
    poses = np.stack([global_pose(f) for f in frames])
    sampling = TrajectorySampling(num_poses=40, interval_length=0.1)
    simulator = PDMSimulator(sampling)
    scorer = PDMScorer(sampling, PDMScorerConfig())
    api = _map_api(MAP_ROOT, frames[0]["map_location"])
    rows = []
    for token, path in entries:
        i = tok2idx.get(token)
        if i is None or i + 8 >= len(frames):
            rows.append({"token": token, "status": "no_frame"})
            continue
        with lzma.open(path, "rb") as f:
            mc = pickle.load(f)
        origin = poses[i]
        ra = mc.ego_state.rear_axle
        future = convert_absolute_to_relative_se2_array(StateSE2(*origin), poses[i + 1 : i + 9])
        if SHIFT:
            sgn = 1.0 if (hash(token) % 2) else -1.0
            future = future.copy()
            future[:, 1] += sgn * SHIFT * np.arange(1, 9) / 8.0
        res = pdm_score(mc, Trajectory(future, TrajectorySampling(num_poses=8, interval_length=0.5)),
                        sampling, simulator, scorer)
        sim = scorer._states[1][:, :3]  # (41, 3) global rear-axle x, y, heading of the scored proposal
        sim_local = convert_absolute_to_relative_se2_array(StateSE2(*origin), sim)

        ours = Region(to_local_geometry(_drivable_union(api, origin, 100.0), origin), inside_positive=True)
        dam = mc.drivable_area_map
        idx = dam.get_indices_of_map_type([SemanticMapLayer.ROADBLOCK, SemanticMapLayer.INTERSECTION,
                                           SemanticMapLayer.DRIVABLE_AREA, SemanticMapLayer.CARPARK_AREA])
        off = to_local_geometry(unary_union([dam._geometries[j] for j in idx]), origin)
        # compare geometry only where it matters: within 60 m of the ego (trajectory extent)
        from shapely.geometry import Point
        disk = Point(0, 0).buffer(60.0)
        a, b = ours.geom.intersection(disk), off.intersection(disk)
        rows.append({
            "token": token, "log": log_name, "status": "ok",
            "origin_err_m": float(np.hypot(ra.x - origin[0], ra.y - origin[1])),
            "geom_symdiff_m2": float(a.symmetric_difference(b).area), "geom_area_m2": float(b.area),
            "dac_official": float(res.drivable_area_compliance),
            "dac_ours_sim": bool(np.all(ours.exact_margin(corners(sim_local)) > 0)),
            "dac_ours_raw": bool(np.all(ours.exact_margin(corners(future)) > 0)),
            "min_margin_raw": float(ours.exact_margin(corners(future)).min()),
            "min_margin_sim": float(ours.exact_margin(corners(sim_local)).min()),
            "pdms_human": float(res.score),
        })
    return rows


def _set_shift(v):
    global SHIFT
    SHIFT = v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--shift", type=float, default=0.0)
    args = ap.parse_args()
    global SHIFT
    SHIFT = args.shift
    paths = sorted(CACHE.glob("*/*/*/metric_cache.pkl"))
    rng = np.random.default_rng(42)
    pick = rng.choice(len(paths), size=min(args.n, len(paths)), replace=False)
    by_log = defaultdict(list)
    for k in pick:
        p = paths[k]
        by_log[p.parts[-4]].append((p.parts[-2], str(p)))
    rows = []
    with Pool(args.workers, initializer=_set_shift, initargs=(args.shift,)) as pool:
        for r in pool.imap_unordered(_work, list(by_log.items())):
            rows.extend(r)
    df = pd.DataFrame(rows)
    out = ROOT / "outputs/metrics" / (f"dac_validation_navtest_shift{args.shift:g}.csv" if args.shift
                                      else "dac_validation_navtest.csv")
    df.to_csv(out, index=False)
    ok = df[df.status == "ok"]
    off = ok.dac_official > 0.5
    print(f"n={len(ok)} (no_frame {int((df.status != 'ok').sum())}); origin err max {ok.origin_err_m.max():.2e} m")
    print(f"G geometry: median symdiff {ok.geom_symdiff_m2.median():.3f} m2, max {ok.geom_symdiff_m2.max():.3f} m2")
    print(f"official human DAC=1 rate {off.mean():.4f}")
    print(f"B ours(sim) vs official agreement {(ok.dac_ours_sim == off).mean():.4f}; "
          f"confusion {pd.crosstab(ok.dac_ours_sim, off).to_dict()}")
    print(f"A ours(raw) vs official agreement {(ok.dac_ours_raw == off).mean():.4f}; "
          f"confusion {pd.crosstab(ok.dac_ours_raw, off).to_dict()}")


if __name__ == "__main__":
    main()
