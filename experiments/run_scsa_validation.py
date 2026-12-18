"""RQ1 (natural semantic distortion of a geometry-only RVQ) + natural-error part of RQ2.

For a trained checkpoint: greedy RVQ codes at depth 1..L for every sample of a split, decode, and evaluate every
applicable predicate exactly on the reconstruction.
Per sample/depth/predicate it records: original label, reconstructed label, binding margin of the original,
and the signed normal component of the natural reconstruction error at the binding element
(u . dp, positive = away from the boundary).

Usage: python experiments/run_scsa_validation.py --ckpt checkpoints/rvq_K256_L4_s42/best.pt --split test
Writes outputs/metrics/scsa_<ckptname>_<split>.csv
"""
import argparse
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from topoaction.data.dataset import load_arrays, log_path, split_logs  # noqa: E402
from topoaction.eval.rate import path_bits  # noqa: E402
from topoaction.models.rvq import RVQConfig, RVQTokenizer  # noqa: E402
from topoaction.semantics.geometry import corners, sample_regions  # noqa: E402


@torch.no_grad()
def reconstruct(model, traj, depth, bs=8192):
    out = []
    for i in range(0, len(traj), bs):
        x = traj[i : i + bs]
        codes = model.greedy_encode(x, depth)
        codes = torch.nn.functional.pad(codes, (0, model.cfg.levels - depth), value=0)
        z = model.codes_to_latent(codes, torch.full((len(x),), depth, device=x.device))
        out.append(model.decode_latent(z))
    return torch.cat(out).cpu().numpy()


def _work(args):
    split, log, futs, recs, ks = args  # futs (n,8,3), recs (L,n,8,3)
    rec = pickle.load(open(log_path(split, log), "rb"))
    rows = []
    for j, k in enumerate(ks):
        regs = sample_regions(rec, int(k))
        for name, reg in regs.items():
            if reg is None:
                continue
            P0 = corners(futs[j])
            f = reg.features(P0)
            s0 = f["q"] * f["m"]
            t, c = np.unravel_index(np.argmin(s0), s0.shape)
            y0 = bool(np.all(s0 > 0))
            for d in range(recs.shape[0]):
                P1 = corners(recs[d, j])
                g1 = reg.exact_margin(P1)
                rows.append({
                    "log": log, "k": int(k), "pred": name, "depth": d + 1, "orig_label": y0,
                    "recon_label": bool(np.all(g1 > 0)), "bind_margin": float(s0[t, c]),
                    "bind_on_edge": bool(f["on_edge"][t, c]), "bind_r": float(f["r"][t, c]),
                    "normal_err": float(f["u"][t, c] @ (P1[t, c] - P0[t, c])),
                    "corner_err_bind": float(np.linalg.norm(P1[t, c] - P0[t, c])),
                    "recon_min_margin": float(g1.min()) if name == "dac" else float(g1.min()),
                    "ade": float(np.linalg.norm(recs[d, j][:, :2] - futs[j][:, :2], axis=-1).mean()),
                })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=dev)
    cfg = RVQConfig(**ck["cfg"])
    sd = ck["model"]
    model = RVQTokenizer(cfg, sd["mean"], sd["std"]).to(dev)
    model.load_state_dict(sd)
    model.eval()

    arr = load_arrays(args.split)
    traj = torch.as_tensor(arr["future"], device=dev)
    recs = np.stack([reconstruct(model, traj, d) for d in range(1, cfg.levels + 1)])  # (L, N, 8, 3)
    logs = split_logs(args.split)
    jobs = []
    for li in np.unique(arr["log_id"]):
        sel = np.where(arr["log_id"] == li)[0]
        jobs.append((args.split, logs[li], arr["future"][sel], recs[:, sel], arr["sample_k"][sel]))
    rows = []
    with Pool(args.workers) as pool:
        for r in pool.imap_unordered(_work, jobs):
            rows.extend(r)
    df = pd.DataFrame(rows)
    sizes = [cfg.codebook_size] * cfg.levels
    df["bits"] = df.depth.map(lambda d: path_bits(d, sizes, variable_depth=False))
    name = Path(args.ckpt).parent.name
    out = ROOT / "outputs/metrics" / f"scsa_{name}_{args.split}.csv"
    df.to_csv(out, index=False)
    df["flip"] = df.orig_label != df.recon_label
    df["unsafe"] = df.orig_label & ~df.recon_label
    summ = df.groupby(["pred", "depth"]).agg(n=("flip", "size"), ade=("ade", "mean"), sfr=("flip", "mean"),
                                             urr=("unsafe", lambda x: x.sum()))
    safe_n = df[df.orig_label].groupby(["pred", "depth"]).size()
    summ["urr"] = summ["urr"] / safe_n
    print(out)
    print(summ.round(4).to_string())


if __name__ == "__main__":
    main()
