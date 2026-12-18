"""Prop. 1 check and pair-level aliasing (spec §9.4) on counterfactual pairs of one split.

For each pair (tau_i, tau_j) of the same scene with conflicting labels and each encoder:
  aliased    = identical complete code path (same depth, same codes) -> identical reconstruction (deterministic G)
  SAR        = fraction of aliased pairs
  SFR_pair   = fraction of pair members whose reconstruction label differs from their own label
Prop. 1: SFR_pair >= SAR / 2 (an aliased pair has one reconstruction, which can match at most one label).
Encoders: greedy RVQ and any search method of BeamSearcher (each member encoded with its own reference).

Usage: python experiments/eval_pairs.py --ckpt checkpoints/rvq_K256_L4_s42/best.pt --split test --tag s42
Writes outputs/metrics/pairs_<split>_<tag>.csv (encoder x depth x predicate, with pair-clustered counts).
"""
import argparse
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from experiments.run_sbrq_comparison import load_model  # noqa: E402
from topoaction.data.dataset import load_arrays, split_logs  # noqa: E402
from topoaction.search.beam import BeamSearcher, SearchConfig  # noqa: E402
from topoaction.search.torch_geometry import EdgeBatch, corners_t  # noqa: E402


def encode(model, method, traj, regions, depth, bits):
    L = model.cfg.levels
    if method == "greedy":
        codes = model.greedy_encode(traj, depth)
        z = model.codes_to_latent(torch.nn.functional.pad(codes, (0, L - depth), value=0),
                                  torch.full((len(traj),), depth, device=traj.device))
        return torch.nn.functional.pad(codes, (0, L - depth), value=-1), model.decode_latent(z)
    cfg = SearchConfig(method=method, beam=8, k_eval=16, depth=depth, lam_b=0.0, sigma=0.1, cert="union")
    out = BeamSearcher(model, cfg, bits).search(traj, regions)
    return out["codes"], out["recon"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--bundle", default="")
    ap.add_argument("--methods", default="greedy,sbrq_bnb")
    ap.add_argument("--depths", default="1,2,3,4")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(ROOT / args.ckpt, dev)
    bits = [int(np.log2(model.cfg.codebook_size))] * model.cfg.levels
    pairs = pickle.load(open(ROOT / f"data/processed/cf_pairs_{args.split}.pkl", "rb"))
    bd = pickle.load(open(ROOT / (args.bundle or f"data/processed/bundle_{args.split}_all.pkl"), "rb"))
    arr = load_arrays(args.split)
    logs = split_logs(args.split)
    pos = {(logs[arr["log_id"][i]], int(arr["sample_k"][i])): j for j, i in enumerate(bd["idx"])}
    keep = [p for p in pairs if (p["log"], p["k"]) in pos]
    rows = []
    for pred in ("dac", "red"):
        P = [p for p in keep if p["pred"] == pred]
        if not P:
            continue
        ti = torch.as_tensor(np.stack([p["traj"] for p in P]), device=dev)
        tj = torch.as_tensor(np.stack([p["traj_cf"] for p in P]), device=dev)
        bidx = [pos[(p["log"], p["k"])] for p in P]
        segs = [bd[f"{pred}_segs"][b] for b in bidx]
        logs_p = np.array([p["log"] for p in P])
        for method in args.methods.split(","):
            for depth in [int(x) for x in args.depths.split(",")]:
                al, fi, fj = [], [], []
                for s in range(0, len(P), args.batch):
                    e = min(len(P), s + args.batch)
                    regs = {pred: EdgeBatch(None, pred == "dac", dev, segments=segs[s:e])}
                    eb = regs[pred]
                    with torch.no_grad():
                        ci, ri = encode(model, method, ti[s:e], regs, depth, bits)
                        cj, rj = encode(model, method, tj[s:e], regs, depth, bits)
                    yi = (eb.exact_margin(corners_t(ti[s:e]).reshape(e - s, 32, 2)) > 0).all(-1)
                    yj = (eb.exact_margin(corners_t(tj[s:e]).reshape(e - s, 32, 2)) > 0).all(-1)
                    assert bool((yi != yj).all()), "pair labels must conflict"
                    li = (eb.exact_margin(corners_t(ri).reshape(e - s, 32, 2)) > 0).all(-1)
                    lj = (eb.exact_margin(corners_t(rj).reshape(e - s, 32, 2)) > 0).all(-1)
                    al.append((ci == cj).all(-1).cpu()); fi.append((li != yi).cpu()); fj.append((lj != yj).cpu())
                al, fi, fj = torch.cat(al).numpy(), torch.cat(fi).numpy(), torch.cat(fj).numpy()
                sar = al.mean()
                sfr_pair = (fi.astype(float) + fj.astype(float)).mean() / 2
                # log-clustered bootstrap CI of SFR_pair - SAR/2 (Prop. 1 slack)
                df = pd.DataFrame({"log": logs_p, "a": al.astype(float), "f": (fi.astype(float) + fj) / 2})
                g = df.groupby("log").agg(a=("a", "sum"), f=("f", "sum"), n=("a", "size"))
                rng = np.random.default_rng(0)
                ix = rng.integers(0, len(g), size=(2000, len(g)))
                slack = (g.f.values[ix].sum(1) - 0.5 * g.a.values[ix].sum(1)) / g.n.values[ix].sum(1)
                rows.append({"method": method, "depth": depth, "pred": pred, "n_pairs": len(P),
                             "n_logs": int(g.shape[0]), "sar": float(sar), "sfr_pair": float(sfr_pair),
                             "half_sar": float(sar / 2), "prop1_holds": bool(sfr_pair >= sar / 2),
                             "slack": float(sfr_pair - sar / 2),
                             "slack_ci95": [float(np.quantile(slack, .025)), float(np.quantile(slack, .975))],
                             "flip_given_alias": float(((fi | fj)[al]).mean()) if al.any() else float("nan"),
                             "both_flip_given_not_alias": float((fi & fj)[~al].mean()) if (~al).any() else float("nan")})
                print(rows[-1], flush=True)
    out = ROOT / "outputs/metrics" / f"pairs_{args.split}_{args.tag}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(out)


if __name__ == "__main__":
    main()
