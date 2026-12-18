"""Fit the K-Disks trajectory vocabulary baseline on the train split (spec §10.1, D36).

Usage: python scripts/fit_kdisks.py --K 256 --seed 42 [--device cpu]
Writes checkpoints/kdisks_K{K}_s{seed}.kdisk.pt (farthest-point centres in normalised pose space, mean, std, per-disk
radii, val corner MSE / ADE / coverage).
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from topoaction.data.dataset import load_arrays  # noqa: E402
from topoaction.models.kdisk_vocab import KDisksVocab, disk_radii, fit_kdisks  # noqa: E402
from topoaction.search.torch_geometry import corners_t  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    dev = torch.device(args.device)
    tr = torch.as_tensor(load_arrays("train")["future"], dtype=torch.float32, device=dev).reshape(-1, 24)
    mean, std = tr.mean(0), tr.std(0).clamp_min(1e-3)
    x = (tr - mean) / std
    C = fit_kdisks(x, args.K, args.seed)
    radii = disk_radii(x, C)
    vocab = KDisksVocab(C, mean, std, radii)
    va = torch.as_tensor(load_arrays("val")["future"], dtype=torch.float32, device=dev)
    code = vocab.greedy_encode(va)
    rec = vocab.decode_latent(vocab.codes_to_latent(code))
    cmse = (corners_t(rec) - corners_t(va)).pow(2).sum(-1).mean().item()
    ade = (rec[..., :2] - va[..., :2]).norm(dim=-1).mean().item()
    n = torch.bincount(code[:, 0], minlength=args.K).float()
    out = ROOT / "checkpoints" / f"kdisks_K{args.K}_s{args.seed}.kdisk.pt"
    torch.save({"centers": C.cpu(), "mean": mean.cpu(), "std": std.cpu(), "radii": radii.cpu(),
                "val_cmse": cmse, "val_ade": ade, "max_radius": float(radii.max()),
                "used_codes": int((n > 0).sum()), "args": vars(args)}, out)
    print(out, f"val corner MSE {cmse:.4f} ADE {ade:.4f} max radius {float(radii.max()):.4f} "
               f"used {int((n > 0).sum())}/{args.K}")


if __name__ == "__main__":
    main()
