"""D26 latency benchmark: all methods back-to-back on the same test subset, no concurrent jobs, warm-up + repeats.

Usage: python scripts/bench_latency.py [--n 2048] [--repeats 3] [--depths 1,2,3,4]
Writes outputs/metrics/latency_bench.csv (method, depth, k, repeat, ms_per_sample, exact_per_sample).
Must run with no other GPU/CPU-heavy job (checked: refuses to start if another topoaction unit is active).
"""
import argparse
import json
import pickle
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from experiments.run_sbrq_comparison import load_model  # noqa: E402
from topoaction.search.beam import BeamSearcher, SearchConfig  # noqa: E402
from topoaction.search.torch_geometry import EdgeBatch  # noqa: E402


def busy_units():
    try:  # other jobs of this project, started as systemd user units named ta-*
        out = subprocess.run(["systemctl", "--user", "list-units", "--state=active", "--no-legend", "ta-*"],
                             capture_output=True, text=True).stdout
    except OSError:  # no systemd on this machine
        return []
    return [l.split()[0] for l in out.splitlines() if l.strip() and "bench" not in l]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2048)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--depths", default="1,2,3,4")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if busy_units():
        sys.exit(f"other jobs active: {busy_units()}")
    dev = torch.device("cuda")
    lock = json.loads((ROOT / "outputs/metrics/locked_g3_hparams.json").read_text())
    model = load_model(ROOT / f"checkpoints/rvq_K256_L4_s{args.seed}/best.pt", dev)
    bits = [int(np.log2(model.cfg.codebook_size))] * model.cfg.levels
    bd = pickle.load(open(ROOT / "data/processed/bundle_test_all.pkl", "rb"))
    idx = np.sort(np.random.default_rng(0).choice(len(bd["idx"]), args.n, replace=False))
    batches = []
    for s in range(0, args.n, args.batch):
        sel = idx[s:s + args.batch]
        batches.append((torch.as_tensor(bd["future"][sel], device=dev),
                        {"dac": EdgeBatch(None, True, dev, segments=[bd["dac_segs"][i] for i in sel]),
                         "red": EdgeBatch(None, False, dev, segments=[bd["red_segs"][i] for i in sel])}))
    configs = []
    for d in [int(x) for x in args.depths.split(",")]:
        configs.append(("geo_beam", d, 16, 8, 0.0, 0.1, "lifted"))
        for k in (4, 16):
            b = min(8, k)
            configs.append(("sem_beam", d, k, b, 0.0, 0.1, "lifted"))
            configs.append(("sym_brq", d, k, b, lock["sym_brq"]["lam_b"], lock["sym_brq"]["sigma"], "lifted"))
            configs.append(("sbrq", d, k, b, lock["sbrq"]["lam_b"], lock["sbrq"]["sigma"], "union"))
            if "sbrq_cps" in lock:
                configs.append(("sbrq_cps", d, k, b, lock["sbrq_cps"]["lam_b"], lock["sbrq_cps"]["sigma"], "union"))
        configs.append(("em_beam", d, 8, 8, lock["em_beam"]["lam_b"], lock["em_beam"]["sigma"], "lifted"))
        configs.append(("em_full", d, 16, 8, 0.0, 0.1, "lifted"))
        for c in ("union", "none"):
            configs.append(("sbrq_bnb", d, 16, 8, 0.0, 0.1, c))
    rows = []
    for meth, d, k, b, lb, sg, cert in configs:
        cfg = SearchConfig(method=meth, beam=b, k_eval=k, depth=d, lam_b=lb, sigma=sg, cert=cert)
        bs = BeamSearcher(model, cfg, bits)
        bs.search(*batches[0])  # warm-up
        for rep in range(args.repeats):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            ex = 0
            for traj, regions in batches:
                ex += bs.search(traj, regions)["counters"].exact_candidates
            torch.cuda.synchronize()
            rows.append({"method": meth, "depth": d, "k_eval": k, "beam": b, "cert": cert, "repeat": rep,
                         "ms_per_sample": 1000 * (time.perf_counter() - t0) / args.n, "exact_per_sample": ex / args.n})
            print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "outputs/metrics/latency_bench.csv", index=False)
    print(df.groupby(["depth", "method", "k_eval", "cert"]).ms_per_sample.agg(["mean", "std"]).to_string())


if __name__ == "__main__":
    main()
