"""Phase 7: train the lightweight token policy on one tokenizer's labels and predict the official navtest tokens.

Same backbone, inputs (official TransFuser BEV + status), data, schedule and evaluation for every tokenizer; only the
token targets (and the decoder used after prediction) change (spec §11.2). No future information at inference.
Usage: python train_policy.py --labels outputs/downstream/labels_rvq_s42_greedy_d2.npz \
           --tok-ckpt checkpoints/rvq_K256_L4_s42/best.pt --seed 42 --tag rvq_greedy_d2_s42
Writes checkpoints/policy_<tag>/{best.pt,metrics.csv} and outputs/downstream/policy_<tag>.npz (token, traj, codes)
plus outputs/downstream/policy_<tag>_meta.json (val NLL / path accuracy, latency).
"""
import argparse
import json
import math
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from experiments.run_sbrq_comparison import load_model
from topoaction.data.dataset import load_arrays, log_path, split_logs
from topoaction.models.policy import TokenPolicy

ROOT = Path(__file__).resolve().parent
BEV = ROOT / "data/processed/bev"


def bev_arrays(split):
    """Packed BEV (N, 64, 128) uint8 and status (N, 8) aligned with load_arrays(split) (train/val) or the sorted
    official token list (test). Cached as .npy."""
    cb, cs, ct = (BEV / f"{split}_bev.npy", BEV / f"{split}_status.npy", BEV / f"{split}_token.npy")
    if cb.exists():
        return np.load(cb, mmap_mode="r"), np.load(cs), np.load(ct)
    bevs, stats, toks = [], [], []
    if split in ("train", "val"):
        for log in split_logs(split):
            d = np.load(BEV / split / f"{log}.npz")
            rec = pickle.load(open(log_path(split, log), "rb"))
            assert np.array_equal(d["frame_idx"], np.asarray(rec["frame_idx"])), log
            bevs.append(d["bev"]); stats.append(d["status"]); toks.append(d["token"])
        n = sum(len(b) for b in bevs)
        assert n == len(load_arrays(split)["future"]), (n, split)
    else:
        for f in sorted((BEV / split).glob("*.npz")):
            d = np.load(f)
            bevs.append(d["bev"]); stats.append(d["status"]); toks.append(d["token"])
    bev, st, tk = np.concatenate(bevs), np.concatenate(stats).astype(np.float32), np.concatenate(toks)
    if split == "test":
        o = np.argsort(tk)
        bev, st, tk = bev[o], st[o], tk[o]
    np.save(cb, bev); np.save(cs, st); np.save(ct, tk)
    return np.load(cb, mmap_mode="r"), st, tk


@torch.no_grad()
def evaluate(model, bev, st, codes, bs=2048):
    model.eval()
    nll, acc1, path = [], [], []
    for s in range(0, len(bev), bs):
        b, x, c = bev[s:s + bs], st[s:s + bs], codes[s:s + bs]
        logits = model(b, x, c)
        nll.append(sum(F.cross_entropy(lg, c[:, lv], reduction="none") for lv, lg in enumerate(logits)))
        acc1.append(logits[0].argmax(-1) == c[:, 0])
        pred, _ = model.beam(b, x, beam=8)
        path.append((pred == c).all(-1))
    model.train()
    return {"nll": torch.cat(nll).mean().item(), "acc_l1": torch.cat(acc1).float().mean().item(),
            "path_acc": torch.cat(path).float().mean().item()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--tok-ckpt", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    dev = torch.device("cuda")
    lab = np.load(ROOT / args.labels)
    depth = int(lab["depth"])
    tr_b, tr_s, _ = bev_arrays("train")
    va_b, va_s, _ = bev_arrays("val")
    te_b, te_s, te_t = bev_arrays("test")
    g = lambda a, dt=None: torch.as_tensor(np.asarray(a), device=dev, dtype=dt)  # noqa: E731
    tr_b, tr_s, va_b, va_s = g(tr_b), g(tr_s), g(va_b), g(va_s)
    tr_c, va_c = g(lab["codes_train"][:, :depth], torch.long), g(lab["codes_val"][:, :depth], torch.long)
    assert len(tr_c) == len(tr_b) and len(va_c) == len(va_b)
    model = TokenPolicy(codebook_size=int(lab["K"]), depth=depth).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * math.ceil(len(tr_b) / args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.05)
    out = ROOT / "checkpoints" / f"policy_{args.tag}"
    out.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    log, best = [], None
    for ep in range(1, args.epochs + 1):
        perm = torch.randperm(len(tr_b), device=dev, generator=gen)
        tot = 0.0
        for s in range(0, len(perm), args.batch):
            i = perm[s:s + args.batch]
            logits = model(tr_b[i], tr_s[i], tr_c[i])
            loss = sum(F.cross_entropy(lg, tr_c[i, lv]) for lv, lg in enumerate(logits))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            tot += loss.item() * len(i)
        ev = evaluate(model, va_b, va_s, va_c)
        rec = {"epoch": ep, "train_nll": tot / len(tr_b), **{f"val_{k}": v for k, v in ev.items()}}
        print(json.dumps(rec), flush=True)
        log.append(rec)
        if best is None or ev["nll"] < best:
            best = ev["nll"]
            torch.save({"model": model.state_dict(), "args": vars(args), "epoch": ep, "val": ev}, out / "best.pt")
    pd.DataFrame(log).to_csv(out / "metrics.csv", index=False)
    # prediction on the official navtest tokens with the best checkpoint
    ck = torch.load(out / "best.pt", map_location=dev)
    model.load_state_dict(ck["model"]); model.eval()
    tok = load_model(ROOT / args.tok_ckpt, dev)
    L = tok.cfg.levels
    te_b, te_s = g(te_b), g(te_s)
    codes, trajs = [], []
    torch.cuda.synchronize(); t0 = time.perf_counter()
    with torch.no_grad():
        for s in range(0, len(te_b), 256):
            c, _ = model.beam(te_b[s:s + 256], te_s[s:s + 256], beam=8)
            z = tok.codes_to_latent(F.pad(c, (0, L - depth), value=0), torch.full((len(c),), depth, device=dev))
            trajs.append(tok.decode_latent(z)); codes.append(c)
    torch.cuda.synchronize()
    ms = 1000 * (time.perf_counter() - t0) / len(te_b)
    dd = ROOT / "outputs/downstream"
    np.savez(dd / f"policy_{args.tag}.npz", token=te_t, traj=torch.cat(trajs).cpu().numpy().astype(np.float32),
             codes=torch.cat(codes).cpu().numpy())
    (dd / f"policy_{args.tag}_meta.json").write_text(json.dumps(
        {"best_epoch": ck["epoch"], "val": ck["val"], "infer_ms_per_sample_b256": ms, "avg_tokens": depth,
         "n_test": int(len(te_b)), "args": vars(args)}, indent=2))
    print("done", args.tag, ck["val"], f"{ms:.3f} ms/sample")


if __name__ == "__main__":
    main()
