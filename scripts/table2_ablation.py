"""Table II (spec §9.5 module ablation, D38 mapping): one row per configuration, test split, mean of 3 seeds.

Sources (all produced by experiments/run_sbrq_comparison.py on navtest, post-D33 search):
  Stage-1 RVQ rows ............ outputs/tables/g3_test_summary.csv  (scripts/aggregate_g3.py)
  Stage-2 (P-CSQ) rows ........ outputs/tables/pcsq_natural.csv     (scripts/aggregate_pcsq.py)
  w/o path search (B = 1) ..... outputs/metrics/g3_test_s{seed}_d{d}_bnbB1{.csv,_summary.json} (D38)
Paired log-clustered bootstrap (2,000 resamples, clusters = logs, seeds pooled) against the full method of the same
depth. Writes outputs/tables/table2_ablation.csv and outputs/metrics/table2_comparisons.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from aggregate_g3 import paired_cluster_bootstrap  # noqa: E402
from topoaction.data.dataset import load_arrays  # noqa: E402

SEEDS = (42, 123, 2026)
DEPTHS = (1, 2, 4)
M = ROOT / "outputs/metrics"
G = pd.read_csv(ROOT / "outputs/tables/g3_test_summary.csv")
P = pd.read_csv(ROOT / "outputs/tables/pcsq_natural.csv")


def g3(method, k, d):
    r = G[(G.method == method) & (G.k_eval == k) & (G.depth == d)]
    if len(r) != 1:
        return None
    r = r.iloc[0]
    return dict(sfr=100 * r.dac_sfr, sfr_crit=100 * r.dac_sfr_crit, cmse=r.cmse, ade=r.ade,
                exact=r.exact_per_sample if r.exact_per_sample == r.exact_per_sample else 0.0, n_seeds=int(r.n_seeds))


def pcsq(variant, method, d):
    r = P[(P.variant == variant) & (P.method == method) & (P.depth == d)]
    if len(r) == 0:
        return None
    return dict(sfr=100 * r.dac_sfr.mean(), sfr_crit=100 * r.dac_sfr_crit.mean(), cmse=r.cmse.mean(), ade=r.ade.mean(),
                exact=float(r.exact_per_sample.fillna(0).mean()), n_seeds=int(r.seed.nunique()))


def b1(d):
    rs = []
    for s in SEEDS:
        f = M / f"g3_test_s{s}_d{d}_bnbB1_summary.json"
        if f.exists():
            rs.append(json.loads(f.read_text())["methods"]["sbrq_bnb"])
    if not rs:
        return None
    mean = lambda k: float(np.mean([r[k] for r in rs]))
    return dict(sfr=100 * mean("dac_sfr"), sfr_crit=100 * mean("dac_sfr_crit"), cmse=mean("cmse"), ade=mean("ade"),
                exact=mean("exact_per_sample"), n_seeds=len(rs))


# (row label, group, source function) — D38 mapping
ROWS = [
    ("Standard RVQ (greedy)", "module", lambda d: g3("greedy", -1, d)),
    ("continued training, no P-CSQ/L_SB (greedy)", "module", lambda d: pcsq("control", "greedy", d)),
    ("P-CSQ only (greedy)", "module", lambda d: pcsq("pcsqonly", "greedy", d)),
    ("L_SB only (greedy)", "module", lambda d: pcsq("sbonly", "greedy", d)),
    ("P-CSQ + L_SB (greedy)", "module", lambda d: pcsq("full", "greedy", d)),
    ("SBRQ only (Stage-1 + SBRQ)", "module", lambda d: g3("sbrq_bnb", -1, d)),
    ("continued training + SBRQ", "module", lambda d: pcsq("control", "sbrq_bnb", d)),
    ("P-CSQ + L_SB + SBRQ", "module", lambda d: pcsq("full", "sbrq_bnb", d)),
    ("L_SB + SBRQ (w/o P-CSQ)", "module", lambda d: pcsq("sbonly", "sbrq_bnb", d)),
    ("w/o signed boundary loss (P-CSQ + SBRQ)", "module", lambda d: pcsq("pcsqonly", "sbrq_bnb", d)),
    ("w/o path search (B = 1)", "search", b1),
    ("w/o certificates (lazy exact)", "search", lambda d: g3("sbrq_bnb_none", -1, d)),
    ("SBRQ shortlist, signed proxy (k = 16)", "proxy", lambda d: g3("sbrq", 16, d)),
    ("w/o signed proxy (symmetric, k = 16)", "proxy", lambda d: g3("sym_brq", 16, d)),
    ("sign-blind isotropic bound (k = 16)", "proxy", lambda d: g3("abl_isotropic", 16, d)),
]

rows = []
for lab, grp, fn in ROWS:
    for d in DEPTHS:
        v = fn(d)
        if v is not None:
            rows.append(dict(row=lab, group=grp, depth=d, bits=8 * d, **v))
T = pd.DataFrame(rows)
(ROOT / "outputs/tables").mkdir(exist_ok=True)
T.to_csv(ROOT / "outputs/tables/table2_ablation.csv", index=False)

# ---- paired comparisons (per-sample files) ----
logs = load_arrays("test")["log_id"]


def flips(csv, method):
    df = pd.read_csv(csv, usecols=["method", "i", "dac_app", "dac_flip", "dac_crit", "cmse"])
    return df[df.method == method].set_index("i").sort_index()


def compare(name, fa, ma, fb, mb, d):
    A, B, C, CA, CB = [], [], [], [], []
    used = []
    for s in SEEDS:
        pa, pb = fa(s, d), fb(s, d)
        if not (pa.exists() and pb.exists()):
            continue
        xa, xb = flips(pa, ma), flips(pb, mb)
        assert (xa.index == xb.index).all() and (xa.dac_app == xb.dac_app).all()
        app = xa.dac_app.values.astype(bool)
        A.append(xa.dac_flip.values[app]); B.append(xb.dac_flip.values[app]); C.append(logs[xa.index.values][app])
        CA.append(xa.cmse.values); CB.append(xb.cmse.values)
        used.append(s)
    a, b, c = (np.concatenate(v).astype(float) for v in (A, B, C))
    diff, ci = paired_cluster_bootstrap(a, b, c)
    ca, cb = np.concatenate(CA), np.concatenate(CB)
    cl = np.concatenate([logs[flips(fa(s, d), ma).index.values] for s in used])
    dc, cic = paired_cluster_bootstrap(ca, cb, cl)
    return dict(name=name, depth=d, seeds=used, sfr_a=100 * a.mean(), sfr_b=100 * b.mean(), sfr_diff_pp=100 * diff,
                sfr_ci95_pp=[100 * ci[0], 100 * ci[1]], cmse_a=float(ca.mean()), cmse_b=float(cb.mean()),
                cmse_diff=dc, cmse_ci95=cic)


base = lambda s, d: M / f"g3_test_s{s}_d{d}_bnb.csv"
b1f = lambda s, d: M / f"g3_test_s{s}_d{d}_bnbB1.csv"
pcq = lambda v: (lambda s, d: M / f"g3_test_pcsq_{v}_s{s}_d{d}.csv")
grd = lambda s, d: M / f"g3_test_s{s}_d{d}_base.csv"
comps = []
for d in (2, 4):
    comps.append(compare("B=1 minus B=8 (sbrq_bnb)", b1f, "sbrq_bnb", base, "sbrq_bnb", d))
for d in DEPTHS:
    comps.append(compare("pcsqonly+sbrq_bnb minus Stage-1 sbrq_bnb", pcq("pcsqonly"), "sbrq_bnb", base, "sbrq_bnb", d))
    comps.append(compare("full+sbrq_bnb minus Stage-1 sbrq_bnb", pcq("full"), "sbrq_bnb", base, "sbrq_bnb", d))
    comps.append(compare("pcsqonly greedy minus Stage-1 greedy", pcq("pcsqonly"), "greedy", grd, "greedy", d))
    comps.append(compare("Stage-1 sbrq_bnb minus Stage-1 greedy", base, "sbrq_bnb", grd, "greedy", d))
    comps.append(compare("pcsqonly+sbrq_bnb minus control+sbrq_bnb", pcq("pcsqonly"), "sbrq_bnb", pcq("control"),
                         "sbrq_bnb", d))
    comps.append(compare("pcsqonly greedy minus control greedy", pcq("pcsqonly"), "greedy", pcq("control"), "greedy", d))
(M / "table2_comparisons.json").write_text(json.dumps(comps, indent=1))

pd.set_option("display.width", 200)
print(T.pivot_table(index="row", columns="bits", values=["sfr", "cmse", "exact"], sort=False).round(4).to_string())
for c in comps:
    print(f"{c['name']:<45} d{c['depth']} seeds={len(c['seeds'])} SFR {c['sfr_a']:.3f} vs {c['sfr_b']:.3f} "
          f"diff {c['sfr_diff_pp']:+.3f} pp [{c['sfr_ci95_pp'][0]:+.3f}, {c['sfr_ci95_pp'][1]:+.3f}]  "
          f"cmse {c['cmse_a']:.4f} vs {c['cmse_b']:.4f} [{c['cmse_ci95'][0]:+.4f}, {c['cmse_ci95'][1]:+.4f}]")
