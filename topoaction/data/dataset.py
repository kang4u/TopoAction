"""Array views of the exported NAVSIM samples for a split (trajectories + sample index)."""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data/processed/navsim"
SPLIT_SOURCE = {"train": "navtrain", "val": "navtrain", "test": "navtest"}


def split_logs(split: str):
    return [x for x in (ROOT / "data/splits" / f"{split}.txt").read_text().split() if x]


def log_path(split: str, log: str) -> Path:
    return PROC / SPLIT_SOURCE[split] / f"{log}.pkl"


def load_arrays(split: str, rebuild: bool = False) -> Dict[str, np.ndarray]:
    """future (N,8,3), speed (N,8), v0 (N,), log_id (N,), sample_k (N,), city_id (N,); cached as npz."""
    cache = PROC / f"arrays_{split}.npz"
    if cache.exists() and not rebuild:
        return dict(np.load(cache, allow_pickle=False))
    fut, spd, v0, log_id, kk, city = [], [], [], [], [], []
    logs = split_logs(split)
    cities = ["us-nv-las-vegas-strip", "us-ma-boston", "us-pa-pittsburgh-hazelwood", "sg-one-north"]
    for i, log in enumerate(logs):
        rec = pickle.load(open(log_path(split, log), "rb"))
        n = len(rec["token"])
        if n == 0:
            continue
        fut.append(rec["future"])
        spd.append(rec["future_speed"])
        v0.append(np.hypot(rec["v0"][:, 0], rec["v0"][:, 1]))
        log_id.append(np.full(n, i))
        kk.append(np.arange(n))
        city.append(np.full(n, cities.index(rec["city"])))
    out = {
        "future": np.concatenate(fut).astype(np.float32), "speed": np.concatenate(spd).astype(np.float32),
        "v0": np.concatenate(v0).astype(np.float32), "log_id": np.concatenate(log_id),
        "sample_k": np.concatenate(kk), "city_id": np.concatenate(city),
    }
    np.savez(cache, **out)
    return out
