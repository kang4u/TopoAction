"""Export NAVSIM logs to per-log pickles (resumable: existing outputs are skipped).

Usage:
  python scripts/export_navsim.py --split navtrain --logs-dir DIR --out data/processed/navsim [--workers 8] [--limit N]
Writes <out>/<split>/<log>.pkl and <out>/<split>/_manifest.json when all logs are done.
"""
import argparse
import json
import os
import pickle
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from topoaction.data.navsim_export import ExportConfig, export_log  # noqa: E402

_CFG = None
_OUT = None


def _init(cfg, out):
    global _CFG, _OUT
    _CFG, _OUT = cfg, out


def _work(path_str):
    path = Path(path_str)
    dst = _OUT / f"{path.stem}.pkl"
    if dst.exists():
        return path.stem, "skip", 0, 0.0
    t = time.time()
    try:
        rec = export_log(path, _CFG)
    except Exception:  # record and continue; failures are listed in the manifest
        return path.stem, "error:" + traceback.format_exc(limit=3), 0, time.time() - t
    tmp = dst.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(rec, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(dst)
    return path.stem, "ok", len(rec["token"]), time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--logs-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--map-root", default=os.environ.get("NUPLAN_MAPS_ROOT", "data/navsim/maps"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out) / args.split
    out.mkdir(parents=True, exist_ok=True)
    logs = sorted(str(p) for p in Path(args.logs_dir).rglob("*.pkl"))
    if args.limit:
        logs = logs[: args.limit]
    cfg = ExportConfig(map_root=args.map_root, stride=args.stride)

    status = {}
    t0 = time.time()
    with Pool(args.workers, initializer=_init, initargs=(cfg, out), maxtasksperchild=50) as pool:
        for k, (name, st, n, dt) in enumerate(pool.imap_unordered(_work, logs), 1):
            status[name] = {"status": st if not st.startswith("error") else "error", "n": n, "sec": round(dt, 2)}
            if st.startswith("error"):
                status[name]["trace"] = st
            print(f"[{k}/{len(logs)}] {name} {st.splitlines()[0]} n={n} {dt:.1f}s elapsed={time.time()-t0:.0f}s",
                  flush=True)

    errors = [k for k, v in status.items() if v["status"] == "error"]
    manifest = {
        "split": args.split, "logs_dir": args.logs_dir, "n_logs": len(logs), "n_errors": len(errors),
        "errors": {k: status[k].get("trace", "") for k in errors}, "config": cfg.__dict__, "elapsed_s": round(time.time() - t0, 1),
    }
    (out / "_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({k: manifest[k] for k in ("split", "n_logs", "n_errors", "elapsed_s")}), flush=True)


if __name__ == "__main__":
    main()
