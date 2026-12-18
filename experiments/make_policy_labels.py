"""Token targets for the Phase-7 policy: encode every train/val expert trajectory with one tokenizer + encoder.

Usage: python experiments/make_policy_labels.py --ckpt checkpoints/rvq_K256_L4_s42/best.pt --name rvq_s42 \
           --method sbrq_bnb --depth 2
Writes outputs/downstream/labels_<name>_<method>_d<depth>.npz: codes_train, codes_val (N, depth), depth, K and the
oracle semantic statistics of the targets (DAC / red-light flip rate of the decoded targets vs the expert).
"""
import argparse
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from experiments.run_sbrq_comparison import load_model  # noqa: E402
from topoaction.search.beam import BeamSearcher, SearchConfig  # noqa: E402
from topoaction.search.torch_geometry import EdgeBatch, corners_t  # noqa: E402


def encode_split(model, bd, method, depth, dev, batch=128):
    L = model.cfg.levels
    bits = [int(np.log2(model.cfg.codebook_size))] * L
    codes, flips = [], {"dac": [], "red": []}
    for s in range(0, len(bd["future"]), batch):
        e = min(len(bd["future"]), s + batch)
        traj = torch.as_tensor(bd["future"][s:e], device=dev)
        regions = {"dac": EdgeBatch(None, True, dev, segments=bd["dac_segs"][s:e]),
                   "red": EdgeBatch(None, False, dev, segments=bd["red_segs"][s:e])}
        with torch.no_grad():
            if method == "greedy":
                c = model.greedy_encode(traj, depth)
            else:
                cfg = SearchConfig(method=method, beam=8, k_eval=16, depth=depth, lam_b=0.0, sigma=0.1, cert="union")
                c = BeamSearcher(model, cfg, bits).search(traj, regions)["codes"][:, :depth]
            z = model.codes_to_latent(torch.nn.functional.pad(c, (0, L - depth), value=0),
                                      torch.full((e - s,), depth, device=dev))
            rec = model.decode_latent(z)
        ref, P = corners_t(traj).reshape(e - s, 32, 2), corners_t(rec).reshape(e - s, 32, 2)
        for k, eb in regions.items():
            y0, y = (eb.exact_margin(ref) > 0).all(-1), (eb.exact_margin(P) > 0).all(-1)
            flips[k].append(((y0 != y) & eb.applicable).cpu())
        codes.append(c.cpu())
    return torch.cat(codes).numpy(), {k: float(torch.cat(v).float().mean()) for k, v in flips.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--method", default="greedy")
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    dev = torch.device(args.device)
    model = load_model(ROOT / args.ckpt, dev)
    out = {"depth": args.depth, "K": model.cfg.codebook_size}
    for split in ("train", "val"):
        bd = pickle.load(open(ROOT / f"data/processed/bundle_{split}_all.pkl", "rb"))
        codes, fl = encode_split(model, bd, args.method, args.depth, dev)
        out[f"codes_{split}"] = codes
        for k, v in fl.items():
            out[f"flip_{k}_{split}"] = v
        print(split, len(codes), fl, flush=True)
        del bd
    path = ROOT / "outputs/downstream" / f"labels_{args.name}_{args.method}_d{args.depth}.npz"
    np.savez(path, **out)
    print(path)


if __name__ == "__main__":
    main()
