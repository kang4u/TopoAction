"""Latency of greedy RVQ encoding + decoding (D26 companion, same protocol as scripts/bench_latency.py).

Same 2,048-sample test subset (rng 0), batch 64, seed-42 RVQ K256 L4, warm-up excluded, 3 repeats, GPU idle.
Timed: greedy_encode + codes_to_latent + decode_latent (what the greedy row of Table I needs to produce a
reconstruction). Writes outputs/metrics/latency_bench_greedy.csv.
"""
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from bench_latency import busy_units  # noqa: E402
from experiments.run_sbrq_comparison import load_model  # noqa: E402

if busy_units():
    sys.exit(f"other jobs active: {busy_units()}")
dev = torch.device("cuda")
model = load_model(ROOT / "checkpoints/rvq_K256_L4_s42/best.pt", dev)
L = model.cfg.levels
bd = pickle.load(open(ROOT / "data/processed/bundle_test_all.pkl", "rb"))
n, batch = 2048, 64
idx = np.sort(np.random.default_rng(0).choice(len(bd["idx"]), n, replace=False))
batches = [torch.as_tensor(bd["future"][idx[s:s + batch]], device=dev) for s in range(0, n, batch)]


@torch.no_grad()
def run(traj, d):
    c = model.greedy_encode(traj, d)
    c = torch.nn.functional.pad(c, (0, L - d), value=0)
    return model.decode_latent(model.codes_to_latent(c, torch.full((len(traj),), d, dtype=torch.long, device=dev)))


rows = []
for d in (1, 2, 3, 4):
    run(batches[0], d)  # warm-up
    for rep in range(3):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for traj in batches:
            run(traj, d)
        torch.cuda.synchronize()
        rows.append({"method": "greedy", "depth": d, "repeat": rep, "ms_per_sample": 1000 * (time.perf_counter() - t0) / n})
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(ROOT / "outputs/metrics/latency_bench_greedy.csv", index=False)
