"""G3: compare search methods on identical batches, model, codebooks and budgets.

Usage:
  python experiments/run_sbrq_comparison.py --ckpt checkpoints/rvq_K256_L4_s42/best.pt --bundle data/processed/bundle_val_4000.pkl \
      --methods greedy,geo_beam,sem_beam,sym_brq,em_beam,sbrq --depth 2 --beam 8 --k-eval 16 --tag val_d2
Writes outputs/metrics/g3_<tag>.csv (per sample x method) and outputs/metrics/g3_<tag>_summary.json.
Final-metric evaluation (labels of the chosen reconstruction) is not counted in any method's cost.
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from topoaction.models.rvq import RVQConfig, RVQTokenizer  # noqa: E402
from topoaction.search.beam import BeamSearcher, Counters, SearchConfig  # noqa: E402
from topoaction.search.torch_geometry import EdgeBatch, corners_t  # noqa: E402


def load_model(path, dev):
    if str(path).endswith(".kmeans.pt"):  # K-Means vocabulary baseline (one-level quantizer interface)
        from topoaction.models.kmeans_vocab import KMeansVocab
        ck = torch.load(path, map_location=dev, weights_only=False)
        return KMeansVocab(ck["centers"], ck["mean"], ck["std"]).to(dev).eval()
    if str(path).endswith(".kdisk.pt"):  # K-Disks vocabulary baseline (same interface)
        from topoaction.models.kdisk_vocab import KDisksVocab
        ck = torch.load(path, map_location=dev, weights_only=False)
        return KDisksVocab(ck["centers"], ck["mean"], ck["std"], ck.get("radii")).to(dev).eval()
    ck = torch.load(path, map_location=dev, weights_only=False)
    m = RVQTokenizer(RVQConfig(**ck["cfg"]), ck["model"]["mean"], ck["model"]["std"]).to(dev)
    m.load_state_dict(ck["model"])
    return m.eval()


def labels(regions, poses):
    P = corners_t(poses).reshape(len(poses), 32, 2)
    return {k: ((eb.exact_margin(P) > 0).all(-1), eb.applicable) for k, eb in regions.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--methods", default="greedy,geo_beam,sem_beam,sym_brq,em_beam,sbrq")
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--variable-depth", action="store_true")
    ap.add_argument("--max-depth", type=int, default=0, help="variable depth: cap on levels (0 = all)")
    ap.add_argument("--beam", type=int, default=8)
    ap.add_argument("--k-eval", type=int, default=16)
    ap.add_argument("--lam-s", type=float, default=1.0)
    ap.add_argument("--lam-b", type=float, default=0.05)
    ap.add_argument("--lam-r", type=float, default=0.0)
    ap.add_argument("--sigma", type=float, default=0.1)
    ap.add_argument("--kappa", type=float, default=0.0)
    ap.add_argument("--proxy", default="", help="ablation: lifted|symmetric|taylor1|taylor2|isotropic")
    ap.add_argument("--cert", default="lifted", help="ablation: lifted|lipschitz|union")
    ap.add_argument("--save-codes", action="store_true", help="store selected codes per sample")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.ckpt, dev)
    K, L = model.cfg.codebook_size, model.cfg.levels
    bits = [int(np.log2(K))] * L
    bd = pickle.load(open(args.bundle, "rb"))
    n = len(bd["idx"]) if not args.limit else min(args.limit, len(bd["idx"]))
    pre = json.loads((ROOT / "outputs/metrics/preregistered_alpha_rho.json").read_text())
    rho = {p: pre[p]["rho_p95_corner_err_m"] for p in ("dac", "red")}

    methods = args.methods.split(",")
    rows, totals = [], {m: {"counters": Counters(), "sec": 0.0} for m in methods}
    for s in range(0, n, args.batch):
        e = min(n, s + args.batch)
        traj = torch.as_tensor(bd["future"][s:e], device=dev)
        regions = {"dac": EdgeBatch(None, True, dev, segments=bd["dac_segs"][s:e]),
                   "red": EdgeBatch(None, False, dev, segments=bd["red_segs"][s:e])}
        ref = corners_t(traj).reshape(len(traj), 32, 2)
        y0, crit = {}, {}
        for k, eb in regions.items():
            f = eb.features(ref)
            sm = (f["q"] * f["m"]).min(-1).values
            y0[k], crit[k] = (f["q"] > 0).all(-1), (sm.abs() < rho[k]) & eb.applicable
        for meth in methods:
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            if meth == "greedy":
                codes = model.greedy_encode(traj, args.depth)
                depth = torch.full((len(traj),), args.depth, device=dev)
                z = model.codes_to_latent(torch.nn.functional.pad(codes, (0, L - args.depth), value=0), depth)
                recon = model.decode_latent(z)
                ctr = Counters(decoder_calls=len(traj))
                equiv = n_ex = None
            else:
                cfg = SearchConfig(method=meth, beam=args.beam, k_eval=args.k_eval, depth=args.depth,
                                   variable_depth=args.variable_depth, max_depth=args.max_depth, lam_s=args.lam_s, lam_b=args.lam_b,
                                   lam_r=args.lam_r, sigma=args.sigma, kappa=args.kappa, proxy=args.proxy,
                                   cert=args.cert)
                out = BeamSearcher(model, cfg, bits).search(traj, regions)
                recon, depth, ctr = out["recon"], out["depth"], out["counters"]
                equiv = out["equiv"] if meth == "sbrq_cps" else None
                n_ex = out["n_exact"] if meth in ("em_full", "sbrq_cps", "sbrq_bnb") else None
                codes = out["codes"]
            if dev.type == "cuda":
                torch.cuda.synchronize()
            totals[meth]["sec"] += time.perf_counter() - t0
            totals[meth]["counters"].add(ctr)
            lab = labels(regions, recon)
            d = (recon[..., :2] - traj[..., :2]).norm(dim=-1)
            cmse = (corners_t(recon) - corners_t(traj)).pow(2).sum(-1).mean((-1, -2))
            for i in range(len(traj)):
                dep = int(depth[i])
                row = {"method": meth, "i": s + i, "depth": dep,
                       "bits": sum(bits[:dep]) + (((args.max_depth or L) - 1).bit_length() if args.variable_depth else 0),
                       "ade": float(d[i].mean()), "fde": float(d[i, -1]), "cmse": float(cmse[i])}
                if equiv is not None:
                    row["equiv"] = bool(equiv[i])
                if n_ex is not None:
                    row["n_exact"] = int(n_ex[i])
                if args.save_codes:
                    row["codes"] = " ".join(str(int(c)) for c in codes[i, :dep])
                for k in regions:
                    app = bool(lab[k][1][i])
                    row[f"{k}_app"] = app
                    row[f"{k}_flip"] = app and bool(lab[k][0][i] != y0[k][i])
                    row[f"{k}_unsafe"] = app and bool(y0[k][i]) and not bool(lab[k][0][i])
                    row[f"{k}_orig_safe"] = app and bool(y0[k][i])
                    row[f"{k}_crit"] = bool(crit[k][i])
                rows.append(row)
        print(f"{e}/{n}", flush=True)

    df = pd.DataFrame(rows)
    out = ROOT / "outputs/metrics" / f"g3_{args.tag}.csv"
    df.to_csv(out, index=False)
    summ = {"args": vars(args), "n": n, "methods": {}}
    for meth in methods:
        g = df[df.method == meth]
        c = totals[meth]["counters"]
        dsem = g.dac_flip.astype(float) + g.red_flip.astype(float)
        r = {"ade": g.ade.mean(), "fde": g.fde.mean(), "bits": g.bits.mean(), "cmse": g.cmse.mean(),
             "j_srd": g.cmse.mean() + args.lam_s * dsem.mean()}
        for k in ("dac", "red"):
            a = g[g[f"{k}_app"]]
            r[f"{k}_sfr"] = a[f"{k}_flip"].mean()
            r[f"{k}_urr"] = a[a[f"{k}_orig_safe"]][f"{k}_unsafe"].mean()
            r[f"{k}_sfr_crit"] = a[a[f"{k}_crit"]][f"{k}_flip"].mean()
        r.update({"exact_per_sample": c.exact_candidates / n, "certified_per_sample": c.certified_candidates / n,
                  "decoder_calls_per_sample": c.decoder_calls / n, "ms_per_sample": 1000 * totals[meth]["sec"] / n})
        if meth == "sbrq_cps":
            r["equiv_frac"] = g.equiv.mean()
            r["overflow_per_sample"] = c.overflow / n
        if meth in ("em_full", "sbrq_cps", "sbrq_bnb"):
            r.update({"exact_p50": g.n_exact.quantile(.5), "exact_p95": g.n_exact.quantile(.95),
                      "exact_max": g.n_exact.max()})
        summ["methods"][meth] = {k: float(v) for k, v in r.items()}
    (ROOT / "outputs/metrics" / f"g3_{args.tag}_summary.json").write_text(json.dumps(summ, indent=2))
    tab = pd.DataFrame(summ["methods"]).T
    cols = ["ade", "dac_sfr", "dac_urr", "dac_sfr_crit", "red_sfr", "exact_per_sample", "certified_per_sample",
            "ms_per_sample"]
    print(tab[cols].to_string(float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
