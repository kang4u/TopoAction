"""G3 test aggregation (D22): per-configuration summaries (mean/std over seeds) and log-clustered paired bootstrap.

Usage: python scripts/aggregate_g3.py
Reads outputs/metrics/g3_test_s{seed}_d{depth}_{suffix}.csv / _summary.json.
Writes outputs/tables/g3_test_summary.csv, outputs/tables/g3_test_by_seed.csv, outputs/metrics/g3_test_comparisons.json.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from topoaction.data.dataset import load_arrays  # noqa: E402

PAT = re.compile(r"g3_(?:test|abl)_s(\d+)_d(\d)_(base|em|emfull|bnb|bnbnone|bnblipschitz|bnblifted|k(\d+)_(sem|sym|sbrq|sbrqU|cps|iso|t1|t2|k25|k50))"
                 r"_summary\.json")
RENAME = {"sbrqU": "sbrq_union", "iso": "abl_isotropic", "t1": "abl_taylor1", "t2": "abl_taylor2", "k25": "abl_kappa0.25",
          "k50": "abl_kappa0.5"}
KM = re.compile(r"g3_test_(k[m|d])(\d+)_s(\d+)_summary\.json")  # D32/D36 K-Means and K-Disks vocabularies
SEEDS = (42, 123, 2026)


def load_summaries():
    rows = []
    for p in sorted((ROOT / "outputs/metrics").glob("g3_*_s*_summary.json")):
        mk = KM.fullmatch(p.name)
        if mk:  # depth 1 by construction; method "km<K>_<method>"
            s = json.loads(p.read_text())
            for raw, r in s["methods"].items():
                kk = s["args"]["k_eval"] if raw == "sem_beam" else None
                rows.append({"seed": int(mk[3]), "depth": 1, "method": f"{mk[1]}{mk[2]}_{raw}", "raw": raw, "k_eval": kk,
                             "csv": p.name[:-13] + ".csv", "lam_b": s["args"]["lam_b"], "sigma": s["args"]["sigma"],
                             **r})
            continue
        mt = PAT.fullmatch(p.name)
        if not mt:
            continue
        seed, depth, kind, k = int(mt[1]), int(mt[2]), mt[3], mt[4]
        s = json.loads(p.read_text())
        for raw, r in s["methods"].items():
            meth = raw
            kk = int(k) if k else (None if meth in ("greedy", "geo_beam") else s["args"]["k_eval"])
            if meth in ("em_beam", "em_full", "sbrq_bnb") or kind.startswith("bnb"):
                kk = None
            meth = RENAME.get(mt[5], meth) if mt[5] else meth
            if kind.startswith("bnb") and kind != "bnb":
                meth = "sbrq_bnb_" + kind[3:]
            rows.append({"seed": seed, "depth": depth, "method": meth, "raw": raw, "k_eval": kk,
                         "csv": p.name[:-13] + ".csv",
                         "lam_b": s["args"]["lam_b"], "sigma": s["args"]["sigma"], **r})
    return pd.DataFrame(rows)


def per_sample(csv, method, cols=("dac_app", "dac_flip", "dac_crit", "dac_unsafe", "dac_orig_safe", "cmse", "ade")):
    df = pd.read_csv(ROOT / "outputs/metrics" / csv, usecols=["method", "i", *cols])
    return df[df.method == method].set_index("i")[list(cols)]


def paired_cluster_bootstrap(a, b, cluster, n_boot=2000, seed=0):
    """a, b: per-unit values (paired), cluster: cluster id per unit. CI of mean(a) - mean(b), resampling clusters."""
    g = pd.DataFrame({"a": a, "b": b, "c": cluster}).groupby("c").agg(sa=("a", "sum"), sb=("b", "sum"),
                                                                      n=("a", "size"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(n_boot, len(g)))
    sa, sb, n = g.sa.values[idx].sum(1), g.sb.values[idx].sum(1), g.n.values[idx].sum(1)
    d = (sa - sb) / n
    return float((g.sa.sum() - g.sb.sum()) / g.n.sum()), [float(np.quantile(d, .025)), float(np.quantile(d, .975))]


def compare(S, logs, depth, ma, ka, mb, kb, seeds, depth_b=None):
    """Pool seeds (clusters = (seed, log) are NOT used; clusters = log so that seeds of one log move together)."""
    A, B, C = {"all": [], "crit": [], "cmse": []}, {"all": [], "crit": [], "cmse": []}, {"all": [], "crit": []}
    used = []
    db = depth if depth_b is None else depth_b
    for s in seeds:
        ra = S[(S.seed == s) & (S.depth == depth) & (S.method == ma) & (S.k_eval.isna() if ka is None else S.k_eval == ka)]
        rb = S[(S.seed == s) & (S.depth == db) & (S.method == mb) & (S.k_eval.isna() if kb is None else S.k_eval == kb)]
        if len(ra) != 1 or len(rb) != 1:
            continue
        xa, xb = per_sample(ra.csv.iloc[0], ra.raw.iloc[0]), per_sample(rb.csv.iloc[0], rb.raw.iloc[0])
        assert (xa.index == xb.index).all() and (xa.dac_app == xb.dac_app).all()
        app = xa.dac_app.values.astype(bool)
        cr = app & xa.dac_crit.values.astype(bool)
        lg = logs[xa.index.values]
        A["all"].append(xa.dac_flip.values[app]); B["all"].append(xb.dac_flip.values[app]); C["all"].append(lg[app])
        A["crit"].append(xa.dac_flip.values[cr]); B["crit"].append(xb.dac_flip.values[cr]); C["crit"].append(lg[cr])
        A["cmse"].append(xa.cmse.values); B["cmse"].append(xb.cmse.values)
        used.append(s)
    if not used:
        return None
    out = {"seeds": used, "a": f"{ma}(k={ka})", "b": f"{mb}(k={kb})", "depth": depth, "depth_b": db}
    for key in ("all", "crit"):
        a, b, c = (np.concatenate(v[key]).astype(float) for v in (A, B, C))
        p, ci = paired_cluster_bootstrap(a, b, c)
        out[f"sfr_{key}"] = {"a": float(a.mean()), "b": float(b.mean()), "diff": p, "ci95": ci,
                             "ci_below_0": ci[1] < 0, "ci_above_0": ci[0] > 0, "n": int(len(a))}
    a, b = np.concatenate(A["cmse"]), np.concatenate(B["cmse"])
    out["cmse"] = {"a": float(a.mean()), "b": float(b.mean())}
    sel = lambda m, k, dd: S[(S.depth == dd) & (S.method == m) & (S.seed.isin(used)) &
                             (S.k_eval.isna() if k is None else S.k_eval == k)]
    for c in ("exact_per_sample", "certified_per_sample", "ms_per_sample", "decoder_calls_per_sample", "ade"):
        out[c] = {"a": float(sel(ma, ka, depth)[c].mean()), "b": float(sel(mb, kb, db)[c].mean())}
    out["exact_ratio_b_over_a"] = out["exact_per_sample"]["b"] / max(out["exact_per_sample"]["a"], 1e-12)
    out["ms_ratio_b_over_a"] = out["ms_per_sample"]["b"] / max(out["ms_per_sample"]["a"], 1e-12)
    return out


def main():
    S = load_summaries()
    if S.empty:
        sys.exit("no test summaries")
    logs = load_arrays("test")["log_id"]
    (ROOT / "outputs/tables").mkdir(exist_ok=True)
    S.drop(columns=["csv", "raw"]).to_csv(ROOT / "outputs/tables/g3_test_by_seed.csv", index=False)
    cols = ["ade", "fde", "cmse", "j_srd", "dac_sfr", "dac_urr", "dac_sfr_crit", "red_sfr", "red_urr", "exact_per_sample",
            "certified_per_sample", "decoder_calls_per_sample", "ms_per_sample", "exact_p95", "exact_max"]
    cols = [c for c in cols if c in S.columns]
    agg = S.assign(k_eval=S.k_eval.fillna(-1)).groupby(["depth", "method", "k_eval"])
    summ = agg[cols].mean().join(agg[["dac_sfr", "dac_sfr_crit", "ade"]].std().add_suffix("_std")).join(
        agg.seed.nunique().rename("n_seeds")).reset_index()
    summ.to_csv(ROOT / "outputs/tables/g3_test_summary.csv", index=False)
    comps = []
    for d in (1, 2, 3, 4):
        comps.append(("P1", compare(S, logs, d, "sbrq", 16, "em_beam", None, SEEDS)))
        for k in (1, 2, 4, 8, 16):
            comps.append(("P2", compare(S, logs, d, "sbrq", k, "sem_beam", k, SEEDS)))
            comps.append(("P3", compare(S, logs, d, "sbrq", k, "sym_brq", k, SEEDS)))
        for k in (1, 2, 4, 8, 16):
            comps.append(("A1", compare(S, logs, d, "sbrq_union", k, "sbrq", k, SEEDS)))
        for k in (4, 16):
            for v in ("abl_isotropic", "abl_taylor1", "abl_taylor2", "abl_kappa0.25", "abl_kappa0.5"):
                comps.append(("A2", compare(S, logs, d, "sbrq", k, v, k, SEEDS)))
        comps.append(("N1", compare(S, logs, d, "sbrq_bnb", None, "em_full", None, SEEDS)))
        for c in ("none", "lipschitz", "lifted"):
            comps.append(("N4", compare(S, logs, d, "sbrq_bnb", None, f"sbrq_bnb_{c}", None, SEEDS)))
        comps.append(("N2", compare(S, logs, d, "sbrq_bnb", None, "sem_beam", 16, SEEDS)))
        comps.append(("N2", compare(S, logs, d, "sbrq_bnb", None, "sbrq", 16, SEEDS)))
        comps.append(("N2", compare(S, logs, d, "em_full", None, "em_beam", None, SEEDS)))
        for k in (1, 2, 4, 8, 16):
            comps.append(("N3", compare(S, logs, d, "sbrq_cps", k, "sem_beam", k, SEEDS)))
            comps.append(("N3", compare(S, logs, d, "sbrq_cps", k, "sbrq", k, SEEDS)))
        comps.append(("S1", compare(S, logs, d, "sbrq", 16, "greedy", None, SEEDS)))
        comps.append(("S2", compare(S, logs, d, "sbrq", 16, "geo_beam", None, SEEDS)))
        comps.append(("S3", compare(S, logs, d, "sem_beam", 16, "greedy", None, SEEDS)))
    for pre in ("km", "kd"):  # D32/D36: semantic search on the vocabulary, equivalence, and RVQ vs the vocabulary
        for K in (256, 1024, 4096):
            tag = ("K" if pre == "km" else "D") + "1"
            comps.append((tag, compare(S, logs, 1, f"{pre}{K}_sbrq_bnb", None, f"{pre}{K}_greedy", None, SEEDS)))
            comps.append((tag, compare(S, logs, 1, f"{pre}{K}_sbrq_bnb", None, f"{pre}{K}_sem_beam", 16, SEEDS)))
            comps.append((tag.replace("1", "2"), compare(S, logs, 1, f"{pre}{K}_sbrq_bnb", None, f"{pre}{K}_em_full", None, SEEDS)))
            for d in (1, 2):  # 8 / 16 bits of RVQ vs log2(K) bits of the vocabulary (rates reported alongside)
                comps.append((tag.replace("1", "3"), compare(S, logs, d, "sbrq_bnb", None, f"{pre}{K}_sbrq_bnb", None, SEEDS, 1)))
                comps.append((tag.replace("1", "3"), compare(S, logs, d, "greedy", None, f"{pre}{K}_greedy", None, SEEDS, 1)))
    res = [dict(test=t, **c) for t, c in comps if c is not None]
    (ROOT / "outputs/metrics/g3_test_comparisons.json").write_text(json.dumps(res, indent=2))
    pd.set_option("display.width", 220)
    print(summ.to_string(float_format=lambda x: f"{x:.4f}"))
    for r in res:
        a, c = r["sfr_all"], r["sfr_crit"]
        print(f"{r['test']} d{r['depth']}/{r['depth_b']} {r['a']:>14} vs {r['b']:<16} seeds={len(r['seeds'])} "
              f"SFR {a['a']:.4f}/{a['b']:.4f} diff {a['diff']:+.4f} [{a['ci95'][0]:+.4f},{a['ci95'][1]:+.4f}] | "
              f"crit diff {c['diff']:+.4f} [{c['ci95'][0]:+.4f},{c['ci95'][1]:+.4f}] | "
              f"exact {r['exact_per_sample']['a']:.1f}/{r['exact_per_sample']['b']:.1f} "
              f"ms {r['ms_per_sample']['a']:.2f}/{r['ms_per_sample']['b']:.2f}")


if __name__ == "__main__":
    main()
