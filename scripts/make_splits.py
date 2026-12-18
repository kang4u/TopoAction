"""Deterministic log-level splits grouped by drive session (D03).

session = log name without the trailing two chunk indices, e.g. 2021.05.12.19.36.12_veh-35.
val = per city, the ceil(10%) navtrain sessions with smallest sha1 hash; train = other navtrain sessions; test = navtest.
Writes data/splits/{train,val,test}.txt and data/splits/manifest.json.
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed/navsim"


def session(log: str) -> str:
    return "_".join(log.split("_")[:2])


def main():
    train_logs = sorted(p.stem for p in (PROC / "navtrain").glob("*.pkl"))
    test_logs = sorted(p.stem for p in (PROC / "navtest").glob("*.pkl"))
    overlap_sessions = sorted({session(x) for x in train_logs} & {session(x) for x in test_logs})
    if overlap_sessions:
        raise SystemExit(f"navtrain/navtest share sessions: {overlap_sessions[:5]} ...")
    # city-stratified: within each city take the ceil(10%) sessions with the smallest sha1 hash as val
    import math
    import pickle
    city_of = {}
    for log in train_logs:
        city_of.setdefault(session(log), pickle.load(open(PROC / "navtrain" / f"{log}.pkl", "rb"))["city"])
    val_sessions = set()
    for city in sorted(set(city_of.values())):
        sess = sorted((s for s, c in city_of.items() if c == city),
                      key=lambda s: hashlib.sha1(s.encode()).hexdigest())
        val_sessions.update(sess[: math.ceil(0.1 * len(sess))])
    splits = {
        "train": [x for x in train_logs if session(x) not in val_sessions],
        "val": [x for x in train_logs if session(x) in val_sessions],
        "test": test_logs,
    }
    out = ROOT / "data/splits"
    out.mkdir(parents=True, exist_ok=True)
    for k, v in splits.items():
        (out / f"{k}.txt").write_text("\n".join(v) + "\n")
    manifest = {
        "rule": "session=date_time_vehicle; per city, val = ceil(10%) sessions with smallest sha1; test=navtest",
        "n_logs": {k: len(v) for k, v in splits.items()},
        "n_sessions": {k: len({session(x) for x in v}) for k, v in splits.items()},
        "train_val_session_overlap": len({session(x) for x in splits["train"]} & {session(x) for x in splits["val"]}),
        "navtrain_navtest_session_overlap": 0,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
