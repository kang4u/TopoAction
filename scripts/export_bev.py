"""Phase 7 policy inputs (D29): official TransFuser BEV semantic map + official ego-status feature per sample.

BEV = navsim TransfuserTargetBuilder._compute_bev_semantic_map at t0 (7 classes: background, road, walkways,
centerline, static objects, vehicles, pedestrians; 128 x 256 pixels at 0.25 m, 32 m ahead, +-32 m lateral) from the
ground-truth map and t0 annotations (privileged perception; no future information). Stored as one byte per pixel at
64 x 128 (bit c set if class c occurs in the 2 x 2 block, so thin centerlines survive). Status = official TransFuser
status_feature: driving command (4), velocity (2), acceleration (2).

Samples: train/val = the frames of our export (same order as load_arrays(split)); test = official navtest
metric-cache tokens (12,146).
Usage: python scripts/export_bev.py --split train [--workers 6]
Writes data/processed/bev/<split>/<log>.npz (bev uint8 (n, 64, 128), status float32 (n, 8), token, frame_idx).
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

LOG_ROOT = Path(os.environ.get("OPENSCENE_DATA_ROOT", "data/navsim/openscene")) / "navsim_logs"
MAP_ROOT = os.environ.get("NUPLAN_MAPS_ROOT", "data/navsim/maps")
CACHE = Path(os.environ.get("NAVSIM_EXP_ROOT", "data/navsim/exp")) / "metric_cache" / "navtest"


def pack(bev: np.ndarray) -> np.ndarray:
    """(128, 256) class map -> (64, 128) uint8 bitmask of classes 1..6 per 2 x 2 block (bit c-1)."""
    out = np.zeros((64, 128), np.uint8)
    for c in range(1, 7):
        m = (bev == c).reshape(64, 2, 128, 2).any(axis=(1, 3))
        out |= (m.astype(np.uint8) << (c - 1))
    return out


def _work(args):
    split, log, frame_sel, out_dir = args
    out = Path(out_dir) / f"{log}.npz"
    if out.exists():
        return log, -1
    from nuplan.common.actor_state.state_representation import StateSE2
    from navsim.agents.transfuser.transfuser_config import TransfuserConfig
    from navsim.agents.transfuser.transfuser_features import TransfuserTargetBuilder
    from navsim.common.dataclasses import Annotations
    from topoaction.data.navsim_export import _map_api, global_pose

    tb = TransfuserTargetBuilder(TransfuserConfig())
    sub = "trainval" if split in ("train", "val") else "test"
    path = next((LOG_ROOT / ("navtrain" if sub == "trainval" else "test")).rglob(f"{log}.pkl"))
    frames = pickle.load(open(path, "rb"))
    map_api = _map_api(MAP_ROOT, frames[0]["map_location"])
    bevs, stats, toks, idxs = [], [], [], []
    for i in frame_sel:
        f = frames[i]
        a = f["anns"]
        ann = Annotations(boxes=a["gt_boxes"], names=a["gt_names"], velocity_3d=a["gt_velocity_3d"],
                          instance_tokens=a["instance_tokens"], track_tokens=a["track_tokens"])
        bev = tb._compute_bev_semantic_map(ann, map_api, StateSE2(*global_pose(f))).numpy().astype(np.int64)
        bevs.append(pack(bev))
        ds = f["ego_dynamic_state"]
        stats.append(np.concatenate([np.asarray(f["driving_command"], np.float32), np.asarray(ds[:2], np.float32),
                                     np.asarray(ds[2:4], np.float32)]))
        toks.append(f["token"]); idxs.append(i)
    np.savez_compressed(out, bev=np.stack(bevs), status=np.stack(stats), token=np.array(toks),
                        frame_idx=np.array(idxs))
    return log, len(idxs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit-logs", type=int, default=0)
    args = ap.parse_args()
    from topoaction.data.dataset import log_path, split_logs
    out_dir = ROOT / "data/processed/bev" / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    if args.split in ("train", "val"):
        for log in split_logs(args.split):
            rec = pickle.load(open(log_path(args.split, log), "rb"))
            jobs.append((args.split, log, [int(i) for i in rec["frame_idx"]], str(out_dir)))
    else:
        want = {}
        for p in CACHE.glob("*/*/*/metric_cache.pkl"):
            want.setdefault(p.parents[2].name, set()).add(p.parent.name)
        for p in sorted((LOG_ROOT / "test").rglob("*.pkl")):
            frames = pickle.load(open(p, "rb"))
            sel = [i for i, f in enumerate(frames) if f["token"] in want.get(p.stem, ())]
            if sel:
                jobs.append(("test", p.stem, sel, str(out_dir)))
    if args.limit_logs:
        jobs = jobs[: args.limit_logs]
    n = 0
    with Pool(args.workers) as pool:
        for log, k in pool.imap_unordered(_work, jobs):
            n += max(k, 0)
    print(args.split, "logs", len(jobs), "new samples", n)


if __name__ == "__main__":
    main()
