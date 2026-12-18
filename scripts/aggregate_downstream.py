"""Downstream aggregation (D30/D31): official NAVSIM v1.1 PDM scores of oracle tokenization and the token policy,
with log-clustered paired bootstrap over tokens (clusters = logs).

Reads outputs/downstream/{oracle,policy}_*.pdms.csv, data/processed/bundle_test_official.pkl (token -> log).
Writes outputs/tables/downstream_oracle.csv, downstream_policy.csv, outputs/metrics/downstream_comparisons.json.
"""
import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
COLS = ("nc", "dac", "ddc", "ttc", "ep", "comfort", "pdms")


def load_all():
    bd = pickle.load(open(ROOT / "data/processed/bundle_test_official.pkl", "rb"))
    log_of = {str(t): str(l) for t, l in zip(bd["token"], bd["log"])}
    out = {}
    for p in sorted((ROOT / "outputs/downstream").glob("*.pdms.csv")):
        d = pd.read_csv(p)
        d["token"] = d.token.astype(str)
        d = d[d.token.isin(log_of)]
        d["log"] = d.token.map(log_of)
        out[p.name.replace(".pdms.csv", "")] = d.set_index("token")
    return out


def boot(a, b, c, n_boot=2000, seed=0):
    g = pd.DataFrame({"a": a, "b": b, "c": c}).groupby("c").agg(sa=("a", "sum"), sb=("b", "sum"), n=("a", "size"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(n_boot, len(g)))
    d = (g.sa.values[idx].sum(1) - g.sb.values[idx].sum(1)) / g.n.values[idx].sum(1)
    return float((g.sa.sum() - g.sb.sum()) / g.n.sum()), [float(np.quantile(d, .025)), float(np.quantile(d, .975))]


def summarize(ds):
    rows = []
    for k, d in ds.items():
        r = {"name": k, "n_tokens": len(d), "n_logs": d.log.nunique()}
        r.update({c: d[c].mean() for c in COLS if c in d})
        rows.append(r)
    return pd.DataFrame(rows)


def comp(ds, a, b):
    """Paired over shared tokens, seeds pooled by averaging per-token scores over the seeds present in each file."""
    A, B = ds[a], ds[b]
    common = A.index.intersection(B.index)
    A, B = A.loc[common], B.loc[common]
    row = {"a": a, "b": b, "n": len(common)}
    for c in ("pdms", "dac", "nc", "ep", "comfort"):
        p, ci = boot(A[c].values, B[c].values, A.log.values)
        row[f"{c}_a"], row[f"{c}_b"], row[f"{c}_diff"], row[f"{c}_ci95"] = float(A[c].mean()), float(B[c].mean()), p, ci
    return row


def main():
    ds = load_all()
    summ = summarize(ds)
    (ROOT / "outputs/tables").mkdir(exist_ok=True)
    summ.to_csv(ROOT / "outputs/tables/downstream_pdms.csv", index=False)
    pd.set_option("display.width", 200)
    print(summ.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    comps = []
    for s in (42, 123, 2026):
        for d in (1, 2, 3, 4):
            a = f"oracle_rvq_s{s}_sbrq_bnb_d{d}"
            if a in ds:
                for b in (f"oracle_rvq_s{s}_greedy_d{d}", f"oracle_rvq_s{s}_sem_beam_d{d}",
                          f"oracle_rvq_s{s}_geo_beam_d{d}"):
                    if b in ds:
                        comps.append({"test": "O", **comp(ds, a, b)})
        for d in (1, 2):
            for a in (f"policy_pcsq_sbrq_d{d}_s{s}", f"policy_rvq_sbrq_d{d}_s{s}"):
                if a in ds:
                    for b in (f"policy_rvq_greedy_d{d}_s{s}",):
                        if b in ds:
                            comps.append({"test": "P", **comp(ds, a, b)})
    (ROOT / "outputs/metrics/downstream_comparisons.json").write_text(json.dumps(comps, indent=2))
    for c in comps:
        print(f"{c['test']} {c['a']:>30} vs {c['b']:<30} PDMS {c['pdms_a']:.4f}/{c['pdms_b']:.4f} "
              f"diff {c['pdms_diff']:+.4f} [{c['pdms_ci95'][0]:+.4f},{c['pdms_ci95'][1]:+.4f}] | "
              f"dac {c['dac_a']:.4f}/{c['dac_b']:.4f} [{c['dac_ci95'][0]:+.4f},{c['dac_ci95'][1]:+.4f}]")


if __name__ == "__main__":
    main()
