"""Fit the K-Means trajectory vocabulary baseline on the train split (D32).

Usage: python scripts/fit_kmeans.py --K 256 --seed 42 [--device cpu]
Writes checkpoints/kmeans_K{K}_s{seed}.kmeans.pt (centers in normalised pose space, mean, std, val corner MSE).
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from topoaction.data.dataset import load_arrays  # noqa: E402
from topoaction.models.kmeans_vocab import KMeansVocab, fit_kmeans  # noqa: E402
from topoaction.search.torch_geometry import corners_t  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    dev = torch.device(args.device)
    tr = torch.as_tensor(load_arrays("train")["future"], dtype=torch.float32, device=dev).reshape(-1, 24)
    mean, std = tr.mean(0), tr.std(0).clamp_min(1e-3)
    C = fit_kmeans((tr - mean) / std, args.K, args.iters, args.seed)
    vocab = KMeansVocab(C, mean, std)
    va = torch.as_tensor(load_arrays("val")["future"], dtype=torch.float32, device=dev)
    code = vocab.greedy_encode(va)
    rec = vocab.decode_latent(vocab.codes_to_latent(code))
    cmse = (corners_t(rec) - corners_t(va)).pow(2).sum(-1).mean().item()
    ade = (rec[..., :2] - va[..., :2]).norm(dim=-1).mean().item()
    out = ROOT / "checkpoints" / f"kmeans_K{args.K}_s{args.seed}.kmeans.pt"
    torch.save({"centers": C.cpu(), "mean": mean.cpu(), "std": std.cpu(), "val_cmse": cmse, "val_ade": ade,
                "args": vars(args)}, out)
    print(out, f"val corner MSE {cmse:.4f} ADE {ade:.4f}")


if __name__ == "__main__":
    main()
