"""Probe NAVSIM/OpenScene log pickles: timing, frame counts, route and traffic-light coverage.

Usage: python scripts/probe_logs.py --logs-dir DIR [--max-logs N]
Read-only. Prints a JSON summary.
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs-dir", required=True)
    ap.add_argument("--max-logs", type=int, default=40)
    args = ap.parse_args()

    files = sorted(Path(args.logs_dir).rglob("*.pkl"))
    rng = np.random.default_rng(42)
    pick = rng.choice(len(files), size=min(args.max_logs, len(files)), replace=False)

    dts, n_frames, has_route, any_red, n_tl = [], [], 0, 0, []
    scene_changes, total = 0, 0
    cities = {}
    for i in sorted(pick):
        frames = pickle.load(open(files[i], "rb"))
        n_frames.append(len(frames))
        ts = np.array([f["timestamp"] for f in frames], dtype=np.int64)
        dts.extend((np.diff(ts) / 1e6).tolist())
        for k, f in enumerate(frames):
            total += 1
            has_route += int(len(f["roadblock_ids"]) > 0)
            tl = f["traffic_lights"]
            n_tl.append(len(tl))
            any_red += int(any(r for _, r in tl))
            if k and f["scene_token"] != frames[k - 1]["scene_token"]:
                scene_changes += 1
            cities[f["map_location"]] = cities.get(f["map_location"], 0) + 1

    dts = np.array(dts)
    out = {
        "n_logs_total": len(files),
        "n_logs_probed": int(len(pick)),
        "frames_per_log": {"min": int(min(n_frames)), "median": float(np.median(n_frames)), "max": int(max(n_frames))},
        "dt_s": {
            "median": float(np.median(dts)),
            "p01": float(np.quantile(dts, 0.01)),
            "p99": float(np.quantile(dts, 0.99)),
            "frac_outside_0.45_0.55": float(np.mean((dts < 0.45) | (dts > 0.55))),
        },
        "frames_total_probed": total,
        "frac_frames_with_route": has_route / total,
        "frac_frames_with_any_red_light_status": any_red / total,
        "tl_entries_per_frame_median": float(np.median(n_tl)),
        "scene_token_changes_within_logs": scene_changes,
        "frames_per_city": cities,
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
