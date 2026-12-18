"""P-CSQ aggregation (D28): natural-sample quality and flip rates per variant, counterfactual-pair semantics
(SAR, SFR_pair, Prop.1 slack) per variant and depth, and paired log-clustered bootstrap of full vs control / rvq.

Reads outputs/metrics/g3_test_pcsq_{full,pcsqonly,sbonly,control}_s{seed}_d{depth}.csv/.json and
outputs/metrics/pairs_test_pcsq_<variant>_s<seed>.csv, pairs_test_rvq_s<seed>.csv.
Writes outputs/tables/pcsq_natural.csv, pcsq_pairs.csv, outputs/metrics/pcsq_comparisons.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from topoaction.data.dataset import load_arrays  # noqa: E402

SEEDS = (42, 123, 2026)
VAR = {"full": "P-CSQ + SB", "pcsqonly": "P-CSQ only", "sbonly": "SB only", "control": "continued training"}
METH = ("greedy", "sbrq_bnb")


def natural():
    rows = []
    for v in VAR:
        for s in SEEDS:
            for d in (1, 2, 3, 4):
                p = ROOT / f"outputs/metrics/g3_test_pcsq_{v}_s{s}_d{d}.csv"
                if not p.exists():
                    continue
                df = pd.read_csv(p)
                for m in METH:
                    x = df[df.method == m]
                    app = x.dac_app.values.astype(bool)
                    rows.append({"variant": v, "seed": s, "depth": d, "method": m, "n": len(x),
                                 "ade": x.ade.mean(), "cmse": x.cmse.mean(),
                                 "dac_sfr": x.dac_flip.values[app].mean() if app.any() else np.nan,
                                 "dac_sfr_crit": x.dac_flip.values[app & x.dac_crit.values.astype(bool)].mean(),
                                 "exact_per_sample": x.n_exact.mean() if "n_exact" in x else np.nan})
    return pd.DataFrame(rows)


def pairs():
    rows = []
    for v in ("rvq",) + tuple(VAR):
        for s in SEEDS:
            stem = "rvq" if v == "rvq" else f"pcsq_{v}"
            p = ROOT / f"outputs/metrics/pairs_test_{stem}_s{s}.csv"
            if not p.exists():
                continue
            df = pd.read_csv(p)
            df = df[df.pred == "dac"]
            for _, r in df.iterrows():
                rows.append({"variant": v, "seed": s, "depth": int(r.depth), "method": r.method, "n_pairs": r.n_pairs,
                             "sar": r.sar, "sfr_pair": r.sfr_pair, "half_sar": r.half_sar,
                             "prop1_holds": r.prop1_holds, "slack": r.slack, "slack_ci95": r.slack_ci95,
                             "flip_given_alias": r.flip_given_alias})
    return pd.DataFrame(rows)


def paired_bootstrap(xa, xb, cluster, n_boot=2000, seed=0):
    g = pd.DataFrame({"a": xa, "b": xb, "c": cluster}).groupby("c").agg(sa=("a", "sum"), sb=("b", "sum"), n=("a", "size"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(n_boot, len(g)))
    d = (g.sa.values[idx].sum(1) - g.sb.values[idx].sum(1)) / g.n.values[idx].sum(1)
    return float((g.sa.sum() - g.sb.sum()) / g.n.sum()), [float(np.quantile(d, .025)), float(np.quantile(d, .975))]


def main():
    logs = load_arrays("test")["log_id"]
    N = natural()
    P = pairs()
    (ROOT / "outputs/tables").mkdir(exist_ok=True)
    N.to_csv(ROOT / "outputs/tables/pcsq_natural.csv", index=False)
    P.to_csv(ROOT / "outputs/tables/pcsq_pairs.csv", index=False)
    comps = []
    for m in METH:
        for d in (1, 2, 3, 4):
            for a, b in (("full", "control"), ("full", "sbonly"), ("full", "pcsqonly")):
                A, B, C, FA, FB, FC = [], [], [], [], [], []
                for s in SEEDS:
                    fa = ROOT / f"outputs/metrics/g3_test_pcsq_{a}_s{s}_d{d}.csv"
                    fb = ROOT / f"outputs/metrics/g3_test_pcsq_{b}_s{s}_d{d}.csv"
                    if not (fa.exists() and fb.exists()):
                        continue
                    xa = pd.read_csv(fa); xb = pd.read_csv(fb)
                    xa, xb = xa[xa.method == m].set_index("i"), xb[xb.method == m].set_index("i")
                    assert (xa.index == xb.index).all()
                    app = xa.dac_app.values.astype(bool)
                    A.append(xa.dac_flip.values[app]); B.append(xb.dac_flip.values[app]); C.append(logs[xa.index.values][app])
                    FA.append(xa.cmse.values); FB.append(xb.cmse.values); FC.append(logs[xa.index.values])
                if not A:
                    continue
                a_, b_, c_ = (np.concatenate(x).astype(float) for x in (A, B, C))
                p, ci = paired_bootstrap(a_, b_, c_)
                fa_, fb_ = np.concatenate(FA), np.concatenate(FB)
                pc, cic = paired_bootstrap(fa_, fb_, np.concatenate(FC))
                comps.append({"method": m, "depth": d, "a": a, "b": b, "seeds": len(A),
                              "sfr_a": float(a_.mean()), "sfr_b": float(b_.mean()), "sfr_diff": p, "sfr_ci95": ci,
                              "cmse_a": float(fa_.mean()), "cmse_b": float(fb_.mean()), "cmse_diff": pc, "cmse_ci95": cic})
    (ROOT / "outputs/metrics/pcsq_comparisons.json").write_text(json.dumps(comps, indent=2))
    pd.set_option("display.width", 240)
    nat = N.groupby(["variant", "method", "depth"]).agg(
        n_seeds=("seed", "nunique"), ade=("ade", "mean"), cmse=("cmse", "mean"),
        sfr=("dac_sfr", "mean"), sfr_sd=("dac_sfr", "std"), sfr_crit=("dac_sfr_crit", "mean"),
        exact=("exact_per_sample", "mean")).reset_index()
    print(nat.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    pr = P.groupby(["variant", "method", "depth"]).agg(sar=("sar", "mean"), sfr_pair=("sfr_pair", "mean"),
                                                       slack=("slack", "mean"), holds=("prop1_holds", "all"),
                                                       fa=("flip_given_alias", "mean")).reset_index()
    print(pr.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    for c in comps:
        print(f"{c['method']:9s} d{c['depth']} {c['a']:>9} vs {c['b']:<9} SFR {c['sfr_a']:.4f}/{c['sfr_b']:.4f} "
              f"diff {c['sfr_diff']:+.4f} [{c['sfr_ci95'][0]:+.4f},{c['sfr_ci95'][1]:+.4f}] | cmse {c['cmse_a']:.4f}/{c['cmse_b']:.4f} "
              f"diff {c['cmse_diff']:+.4f} [{c['cmse_ci95'][0]:+.4f},{c['cmse_ci95'][1]:+.4f}]")


if __name__ == "__main__":
    main()
