"""Stage 2: semantic-aware tokenizer training (P-CSQ + signed boundary loss), initialised from a Stage-1 checkpoint.

L = D_geo(natural, greedy ST, quantizer dropout) + L_VQ + lam_a * L_P-CSQ(pairs) + lam_b * L_SB(pairs)
`--control` trains the same number of steps with lam_a = lam_b = 0 (continued-training control, same codebook
mechanism), which isolates the effect of the semantic losses from the effect of additional training.

Usage: python train_pcsq.py --seed 42 --lam-a 0.1 --lam-b 0.01 --temp 0.02 --tag a0.1 [--steps 6000] [--control]
Writes checkpoints/pcsq_<tag>_s<seed>/{best,last}.pt (Stage-1 format, loadable by run_sbrq_comparison.load_model),
metrics.csv and config.json. Checkpoint selection on val (D28): J_val = mean over depths 1-4 of the val J_SRD
(corner MSE + DAC/red flips, lam_s = 1) of greedy encodings on bundle_val_4000; SAR on val pairs is logged.
"""
import argparse
import json
import math
import pickle
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from experiments.run_sbrq_comparison import load_model
from topoaction.data.dataset import load_arrays
from topoaction.models.pcsq import GradCodebooks, pcsq_losses, rvq_forward
from topoaction.search.torch_geometry import EdgeBatch, corners_t

ROOT = Path(__file__).resolve().parent


def load_pairs(split, dev):
    pairs = pickle.load(open(ROOT / f"data/processed/cf_pairs_{split}.pkl", "rb"))
    f = lambda key, fk: torch.as_tensor(np.stack([p[key][fk] for p in pairs]), device=dev)  # noqa: E731
    out = {"ti": torch.as_tensor(np.stack([p["traj"] for p in pairs]), device=dev),
           "tj": torch.as_tensor(np.stack([p["traj_cf"] for p in pairs]), device=dev)}
    for key, name in (("feat", "fi"), ("feat_cf", "fj")):
        out[name] = {"m": f(key, "m").reshape(len(pairs), 32), "u": f(key, "u").reshape(len(pairs), 32, 2)}
    return out


def take(P, idx):
    return (P["ti"][idx], P["tj"][idx], {k: v[idx] for k, v in P["fi"].items()}, {k: v[idx] for k, v in P["fj"].items()})


@torch.no_grad()
def greedy_codes(model, cbs, traj, depth):
    r = model.encode_latent(traj)
    codes = []
    for emb in list(cbs.embed)[:depth]:
        d = r.pow(2).sum(-1, keepdim=True) - 2 * r @ emb.t() + emb.pow(2).sum(-1)[None]
        idx = d.argmin(-1)
        codes.append(idx)
        r = r - emb[idx]
    return torch.stack(codes, -1)


class ValBundle:
    """bundle_val_4000 with prebuilt edge batches and reference labels (for val J_SRD of greedy encodings)."""

    def __init__(self, dev, chunk=500):
        bd = pickle.load(open(ROOT / "data/processed/bundle_val_4000.pkl", "rb"))
        self.items = []
        for s in range(0, len(bd["idx"]), chunk):
            e = s + chunk
            traj = torch.as_tensor(bd["future"][s:e], device=dev)
            regs = {"dac": EdgeBatch(None, True, dev, segments=bd["dac_segs"][s:e]),
                    "red": EdgeBatch(None, False, dev, segments=bd["red_segs"][s:e])}
            ref = corners_t(traj).reshape(len(traj), 32, 2)
            y0 = {k: (eb.exact_margin(ref) > 0).all(-1) for k, eb in regs.items()}
            self.items.append((traj, regs, y0))


@torch.no_grad()
def evaluate(model, cbs, vb: ValBundle, val_pairs):
    """Val J_SRD (lam_s = 1, D20) of greedy encodings per depth on bundle_val_4000, and pair aliasing rate (SAR)."""
    model.eval()
    res = {}
    for d in (1, 2, 3, 4):
        cm, fl = [], []
        for traj, regs, y0 in vb.items:
            rec = model.decode_latent(cbs.latent(greedy_codes(model, cbs, traj, d)))
            cm.append((corners_t(rec) - corners_t(traj)).pow(2).sum(-1).mean((-1, -2)))
            P = corners_t(rec).reshape(len(rec), 32, 2)
            f = sum((((eb.exact_margin(P) > 0).all(-1) != y0[k]) & eb.applicable).float() for k, eb in regs.items())
            fl.append(f)
        res[f"cmse_d{d}"] = torch.cat(cm).mean().item()
        res[f"dsem_d{d}"] = torch.cat(fl).mean().item()
        res[f"j_d{d}"] = res[f"cmse_d{d}"] + res[f"dsem_d{d}"]
        a = (greedy_codes(model, cbs, val_pairs["ti"], d) == greedy_codes(model, cbs, val_pairs["tj"], d)).all(-1)
        res[f"sar_d{d}"] = a.float().mean().item()
    res["j_val"] = float(np.mean([res[f"j_d{d}"] for d in (1, 2, 3, 4)]))
    model.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--init", default="")
    ap.add_argument("--lam-a", type=float, default=0.1)
    ap.add_argument("--lam-b", type=float, default=0.01)
    ap.add_argument("--temp", type=float, default=0.02)
    ap.add_argument("--lam-sb", type=float, default=0.01, help="signed hinge weight inside the path energy A")
    ap.add_argument("--lam-lat", type=float, default=0.1, help="latent matching weight inside A")
    ap.add_argument("--sigma", type=float, default=0.1)
    ap.add_argument("--kappa", type=float, default=0.0)
    ap.add_argument("--beam", type=int, default=8)
    ap.add_argument("--depths", default="2,3,4")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--pair-batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--control", action="store_true")
    ap.add_argument("--pairs-train", default="train", help="split of the training pairs (smoke tests only: val)")
    ap.add_argument("--out-root", default="checkpoints")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    if args.control:
        args.lam_a = args.lam_b = 0.0
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    dev = torch.device(args.device)
    init = args.init or f"checkpoints/rvq_K256_L4_s{args.seed}/best.pt"
    model = load_model(ROOT / init, dev).train()
    cbs = GradCodebooks(model).to(dev)
    out = ROOT / args.out_root / f"pcsq_{args.tag}_s{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({**vars(args), "init": init}, indent=2))
    train = torch.as_tensor(load_arrays("train")["future"], device=dev)
    vb = ValBundle(dev)
    P = load_pairs(args.pairs_train, dev)
    VP = load_pairs("val", dev)
    depths = [int(x) for x in args.depths.split(",")]
    params = list(model.encoder.parameters()) + list(model.decoder.parameters()) + list(cbs.parameters())
    opt = torch.optim.Adam(params, lr=args.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))
    log, best = [], None
    g = torch.Generator(device=dev).manual_seed(args.seed)
    t0 = time.time()
    for step in range(1, args.steps + 1):
        x = train[torch.randint(0, len(train), (args.batch,), device=dev, generator=g)]
        n = len(x)
        depth = torch.full((n,), model.cfg.levels, device=dev)
        drop = torch.rand(n, device=dev, generator=g) < model.cfg.quantizer_dropout
        depth = torch.where(drop, torch.randint(1, model.cfg.levels + 1, (n,), device=dev, generator=g), depth)
        recon, vq, _ = rvq_forward(model, cbs, x, depth, model.cfg.beta)
        geo = (corners_t(recon) - corners_t(x)).pow(2).sum(-1).mean()
        loss = geo + vq
        rec = {"step": step, "geo": geo.item(), "vq": vq.item()}
        if args.lam_a > 0 or args.lam_b > 0:
            idx = torch.randint(0, len(P["ti"]), (args.pair_batch,), device=dev, generator=g)
            d = depths[step % len(depths)]
            pl = pcsq_losses(model, cbs, *take(P, idx), depth=d, beam=args.beam, temp=args.temp, lam_sb=args.lam_sb,
                             lam_lat=args.lam_lat, sigma=args.sigma, kappa=args.kappa)
            loss = loss + args.lam_a * pl["pcsq"] + args.lam_b * pl["sb"]
            rec.update({"pcsq": pl["pcsq"].item(), "sb": pl["sb"].item(), "p_alias": pl["p_alias"].mean().item(),
                        "hard_alias": pl["hard_alias"].float().mean().item()})
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step()
        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate(model, cbs, vb, VP)
            rec.update(ev); rec["elapsed_s"] = time.time() - t0
            print(json.dumps(rec), flush=True)
            cbs.write_back(model)
            ck = {"cfg": asdict(model.cfg), "model": model.state_dict(), "step": step, "args": vars(args), "val": ev}
            torch.save(ck, out / "last.pt")
            if best is None or ev["j_val"] < best:
                best = ev["j_val"]
                torch.save(ck, out / "best.pt")
        log.append(rec)
    import pandas as pd
    pd.DataFrame(log).to_csv(out / "metrics.csv", index=False)


if __name__ == "__main__":
    main()
