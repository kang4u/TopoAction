"""Aggregate RQ1 results over codebook sizes and seeds (test split).

Reads outputs/metrics/scsa_rvq_K{K}_L4_s{seed}_test.csv; critical subset uses the locked rho (D19).
Writes outputs/tables/rq1_test.csv (per K, depth, predicate: mean and sd over seeds) and prints a markdown table.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def per_run(df: pd.DataFrame, rho: dict) -> pd.DataFrame:
    df = df.copy()
    df["flip"] = df.orig_label != df.recon_label
    df["unsafe"] = df.orig_label & ~df.recon_label
    df["crit"] = df.apply(lambda r: abs(r.bind_margin) < rho[r.pred], axis=1)
    rows = []
    for (pred, depth), g in df.groupby(["pred", "depth"]):
        safe = g[g.orig_label]
        c = g[g.crit]
        rows.append({
            "pred": pred, "depth": depth, "bits": int(g.bits.iloc[0]), "n": len(g), "ade": g.ade.mean(),
            "sfr": g.flip.mean(), "urr": safe.unsafe.mean(), "n_crit": len(c), "sfr_crit": c.flip.mean(),
            "urr_crit": c[c.orig_label].unsafe.mean(), "sfr_noncrit": g[~g.crit].flip.mean(),
        })
    return pd.DataFrame(rows)


def main():
    pre = json.loads((ROOT / "outputs/metrics/preregistered_alpha_rho.json").read_text())
    rho = {p: pre[p]["rho_p95_corner_err_m"] for p in ("dac", "red")}
    runs = []
    for f in sorted((ROOT / "outputs/metrics").glob("scsa_rvq_K*_L4_s*_test.csv")):
        K = int(f.name.split("_K")[1].split("_")[0])
        seed = int(f.name.split("_s")[-1].split("_")[0])
        r = per_run(pd.read_csv(f), rho)
        r["K"], r["seed"] = K, seed
        runs.append(r)
    allr = pd.concat(runs)
    metrics = ["ade", "sfr", "urr", "sfr_crit", "urr_crit", "sfr_noncrit"]
    agg = allr.groupby(["pred", "K", "depth", "bits"])[metrics].agg(["mean", "std"])
    agg["n_seeds"] = allr.groupby(["pred", "K", "depth", "bits"]).seed.nunique()
    out = ROOT / "outputs/tables/rq1_test.csv"
    agg.to_csv(out)
    allr.to_csv(ROOT / "outputs/tables/rq1_test_per_seed.csv", index=False)
    print(out)
    for pred in ("dac", "red"):
        print(f"\n### {pred.upper()} (test; mean ± sd over seeds; critical: |binding margin| < {rho[pred]:.3f} m)\n")
        print("| K | bits | seeds | ADE (m) | SFR | URR | SFR crit | URR crit | SFR non-crit |")
        print("|---|---|---|---|---|---|---|---|---|")
        for (p, K, d, b), row in agg.loc[pred].reset_index().assign(p=pred).set_index(
                ["p", "K", "depth", "bits"]).iterrows():
            f = lambda m, s=100: f"{row[(m, 'mean')] * s:.2f} ± {np.nan_to_num(row[(m, 'std')]) * s:.2f}"  # noqa
            print(f"| {K} | {b} | {int(row['n_seeds'].iloc[0]) if hasattr(row['n_seeds'], 'iloc') else int(row['n_seeds'])}"
                  f" | {row[('ade', 'mean')]:.3f} | {f('sfr')} | {f('urr')} | {f('sfr_crit')} | {f('urr_crit')} |"
                  f" {f('sfr_noncrit')} |")


if __name__ == "__main__":
    main()
