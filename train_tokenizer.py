"""Geometric pretraining of the baseline RVQ tokenizer (Stage 1).

Usage: python train_tokenizer.py --codebook-size 256 --levels 4 --seed 42 [--epochs 60] [--quick]
Outputs: checkpoints/rvq_K{K}_L{L}_s{seed}/{last,best}.pt, metrics.csv (per epoch), config.json
Resumable: re-running continues from last.pt.
"""
import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from topoaction.data.dataset import load_arrays
from topoaction.models.rvq import RVQConfig, RVQTokenizer
from topoaction.semantics.geometry import CORNER_OFFSETS

ROOT = Path(__file__).resolve().parent


def corners_t(poses: torch.Tensor) -> torch.Tensor:
    off = torch.as_tensor(CORNER_OFFSETS, dtype=poses.dtype, device=poses.device)
    c, s = torch.cos(poses[..., 2:3]), torch.sin(poses[..., 2:3])
    x = poses[..., 0:1] + c * off[:, 0] - s * off[:, 1]
    y = poses[..., 1:2] + s * off[:, 0] + c * off[:, 1]
    return torch.stack([x, y], -1)


def corner_mse(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    return (corners_t(pred) - corners_t(gt)).pow(2).sum(-1).mean()


@torch.no_grad()
def evaluate(model: RVQTokenizer, traj: torch.Tensor, bs: int = 8192):
    model.eval()
    res = {}
    for depth in range(1, model.cfg.levels + 1):
        ade, fde, mx, cerr, used = [], [], [], [], [set() for _ in range(depth)]
        counts = [torch.zeros(model.cfg.codebook_size, device=traj.device) for _ in range(depth)]
        for i in range(0, len(traj), bs):
            x = traj[i : i + bs]
            codes = model.greedy_encode(x, depth)
            rec = model.decode_latent(model.codes_to_latent(
                torch.nn.functional.pad(codes, (0, model.cfg.levels - depth), value=0),
                torch.full((len(x),), depth, device=x.device)))
            d = (rec[..., :2] - x[..., :2]).norm(dim=-1)
            ade.append(d.mean(-1)); fde.append(d[:, -1]); mx.append(d.max(-1).values)
            cerr.append((corners_t(rec) - corners_t(x)).norm(dim=-1).amax(dim=(-1, -2)))
            for lv in range(depth):
                counts[lv] += torch.bincount(codes[:, lv], minlength=model.cfg.codebook_size)
        p = [c / c.sum() for c in counts]
        res[depth] = {
            "ade": torch.cat(ade).mean().item(), "fde": torch.cat(fde).mean().item(),
            "max_err": torch.cat(mx).mean().item(), "corner_max_err": torch.cat(cerr).mean().item(),
            "util": [float((c > 0).float().mean()) for c in counts],
            "perplexity": [float(torch.exp(-(q[q > 0] * q[q > 0].log()).sum())) for q in p],
        }
    model.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--codebook-size", type=int, default=256)
    ap.add_argument("--levels", type=int, default=4)
    ap.add_argument("--latent", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--quick", action="store_true", help="2 epochs on 20k samples (smoke test)")
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name = f"rvq_K{args.codebook_size}_L{args.levels}_s{args.seed}" + ("_quick" if args.quick else "")
    out = ROOT / "checkpoints" / name
    out.mkdir(parents=True, exist_ok=True)

    tr = torch.as_tensor(load_arrays("train")["future"], device=dev)
    va = torch.as_tensor(load_arrays("val")["future"], device=dev)
    if args.quick:
        tr, va, args.epochs = tr[:20000], va[:5000], 10
    flat = tr.reshape(len(tr), -1)
    mean, std = flat.mean(0), flat.std(0).clamp_min(1e-3)  # train-only statistics

    cfg = RVQConfig(latent=args.latent, hidden=args.hidden, levels=args.levels, codebook_size=args.codebook_size)
    model = RVQTokenizer(cfg, mean, std).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = math.ceil(len(tr) / args.batch)
    warm = max(1, min(500, int(0.05 * args.epochs * steps_per_epoch)))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, s / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / (args.epochs * steps_per_epoch)))))
    start, best = 0, float("inf")
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=dev)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, best = ck["epoch"] + 1, ck["best"]
        torch.set_rng_state(ck["rng"].cpu())
    (out / "config.json").write_text(json.dumps({"args": vars(args), "rvq": asdict(cfg), "n_train": len(tr),
                                                 "n_val": len(va)}, indent=2))
    log = open(out / "metrics.csv", "a")
    if start == 0:
        log.write("epoch,train_loss,commit,val_ade_L1,val_ade_Lmax,val_fde_Lmax,val_corner_max_Lmax,util_min,"
                  "perplexity_min,sec\n")
    for ep in range(start, args.epochs):
        t0 = time.time()
        perm = torch.randperm(len(tr), device=dev)
        tot, com = 0.0, 0.0
        for i in range(0, len(tr), args.batch):
            x = tr[perm[i : i + args.batch]]
            rec, commit, _ = model(x)
            loss = corner_mse(rec, x) + commit
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            tot += loss.item() * len(x); com += commit.item() * len(x)
        ev = evaluate(model, va)
        L = args.levels
        crit = ev[L]["corner_max_err"]
        row = [ep, tot / len(tr), com / len(tr), ev[1]["ade"], ev[L]["ade"], ev[L]["fde"], crit,
               min(min(v["util"]) for v in ev.values()), min(min(v["perplexity"]) for v in ev.values()),
               time.time() - t0]
        log.write(",".join(f"{v:.5f}" if isinstance(v, float) else str(v) for v in row) + "\n"); log.flush()
        print(f"ep {ep} loss {row[1]:.4f} ADE@1 {row[3]:.3f} ADE@{L} {row[4]:.3f} FDE@{L} {row[5]:.3f} "
              f"util_min {row[7]:.2f} ppl_min {row[8]:.1f} {row[9]:.1f}s", flush=True)
        if crit < best:
            best = crit
            torch.save({"model": model.state_dict(), "cfg": asdict(cfg), "epoch": ep, "val": ev}, out / "best.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": ep,
                    "best": best, "rng": torch.get_rng_state()}, out / "last.pt")
    (out / "final_eval_val.json").write_text(json.dumps(evaluate(model, va), indent=2))


if __name__ == "__main__":
    main()
