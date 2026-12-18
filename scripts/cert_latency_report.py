"""Summarise the certificate latency ablation (scripts/bench_cert_latency.py) without touching the paper sources.

Inputs : outputs/metrics/cert_latency_{A,B,C,chunk,profile,verify}.csv, cert_latency_env.json,
         outputs/tables/table2_ablation.csv and g3_test_summary.csv (SFR / cMSE / exact columns of Table II)
Outputs: outputs/tables/cert_latency_summary.csv  (per protocol, config, depth: mean over seeds of the per-seed mean
                                                    over repeats, s.d. over seeds, exact tests)
         outputs/tables/cert_latency_decomposition.csv (speed-up factors, per seed and mean)
         addenda/cert_latency/tab_ablation_latency.tex  (Table II with a 32-bit latency column, latency subset)
         addenda/cert_latency/tab_cert_latency.tex      (compact table: sources of the speed-up, subset + critical)
         addenda/cert_latency/tab_supp_cert_latency.tex (supplement: every rate and protocol)
         addenda/cert_latency/*.csv                      (copies of the summary tables and raw timings)
"""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
M, T = ROOT / "outputs/metrics", ROOT / "outputs/tables"
ADD = ROOT / "addenda/cert_latency"
ADD.mkdir(parents=True, exist_ok=True)
SEEDS = (42, 123, 2026)

raw = {p: pd.read_csv(M / f"cert_latency_{p}.csv") for p in ("A", "B", "Bx", "C", "chunk")}
ver = pd.read_csv(M / "cert_latency_verify.csv")
prof = pd.read_csv(M / "cert_latency_profile.csv")
env = json.loads((M / "cert_latency_env.json").read_text())

# ---- decisions unchanged: every verified configuration reproduces the stored per-trajectory outputs ----
assert (ver.exact_mismatch <= 0).all() and (ver.max_abs_cmse_diff < 1e-9).all(), ver
assert np.allclose(ver.exact_mean, ver.exact_mean_stored_summary, rtol=0, atol=1e-9), ver
assert set(ver.seed) == set(SEEDS)

# ---- per-seed means over repeats, then mean and s.d. over seeds ----
rows = []
for p, d in raw.items():
    g = d.groupby(["config", "depth", "chunk", "seed"]).agg(ms=("ms_per_sample", "mean"), ms_rep_sd=(
        "ms_per_sample", "std"), exact=("exact_per_sample", "mean"), n=("n", "first")).reset_index()
    for (c, dep, ch), x in g.groupby(["config", "depth", "chunk"]):
        rows.append({"protocol": p, "config": c, "depth": dep, "bits": 8 * dep, "chunk": ch, "n": int(x.n.iloc[0]),
                     "seeds": len(x), "ms": x.ms.mean(), "ms_sd_seeds": x.ms.std(ddof=1) if len(x) > 1 else 0.0,
                     "ms_min_seed": x.ms.min(), "ms_max_seed": x.ms.max(), "max_rep_sd": x.ms_rep_sd.max(),
                     "exact": x.exact.mean()})
S = pd.DataFrame(rows).sort_values(["protocol", "depth", "chunk", "config"])
S.to_csv(T / "cert_latency_summary.csv", index=False)


def ms(p, c, d=4, ch=16, seed=None):
    d_ = raw[p]
    x = d_[(d_.config == c) & (d_.depth == d) & (d_.chunk == ch)]
    if seed is not None:
        x = x[x.seed == seed]
    assert len(x), (p, c, d, ch, seed)
    return x.groupby("seed").ms_per_sample.mean()


# ---- speed-up decomposition (protocol B: the paper's latency subset, which includes fully labelled search) ----
dec = []
for d in (2, 4):
    f, lb, lip, sgn, sb, geo = (ms("B", c, d) for c in ("full", "lb", "lb_lip", "lb_sgn", "sbrq", "geo"))
    per = pd.DataFrame({"full_over_sbrq": f / sb, "full_over_lb": f / lb, "lb_over_sbrq": lb / sb,
                        "lb_over_lip": lb / lip, "lip_over_sbrq": lip / sb, "lb_over_sgn": lb / sgn,
                        "sgn_over_sbrq": sgn / sb,
                        # labelling overhead above the label-free geometry beam (decoding + ranking floor)
                        "ovh_full": f - geo, "ovh_lb": lb - geo, "ovh_lip": lip - geo, "ovh_sgn": sgn - geo,
                        "ovh_sbrq": sb - geo})
    per["share_log_lb"] = np.log(per.full_over_lb) / np.log(per.full_over_sbrq)
    per["ovh_removed_by_lb_pct"] = 100 * (1 - per.ovh_lb / per.ovh_full)
    per["ovh_removed_by_cert_pct"] = 100 * (1 - per.ovh_sbrq / per.ovh_lb)
    per = per.reset_index().assign(depth=d, bits=8 * d)
    dec.append(per)
D = pd.concat(dec)
Dm = D.groupby("bits").mean(numeric_only=True).reset_index().assign(seed="mean")
D = pd.concat([D, Dm])
D.to_csv(T / "cert_latency_decomposition.csv", index=False)

# ---- best chunk per certificate set (is the lower-bound-only baseline under-tuned?) ----
ch = pd.concat([raw["chunk"], raw["B"][(raw["B"].depth == 4) & raw["B"].config.isin(["lb", "lb_lip", "lb_sgn",
                                                                                         "sbrq"])]])
CH = ch.groupby(["config", "chunk", "seed"]).ms_per_sample.mean().groupby(["config", "chunk"]).mean().unstack(0)
CH.to_csv(T / "cert_latency_chunk.csv")

# ---- Table II with a latency column (paper protocol: 2,048-input latency subset, 32 bits, mean of three seeds) ----
T2 = pd.read_csv(T / "table2_ablation.csv")
G = pd.read_csv(T / "g3_test_summary.csv")


def t2(label):
    r = T2[T2.row == label].set_index("bits")
    return {b: (r.loc[b, "sfr"], r.loc[b, "cmse"], r.loc[b, "exact"]) for b in r.index}


def g3(method, k=-1):
    out = {}
    for d in (1, 2, 4):
        r = G[(G.method == method) & (G.k_eval == k) & (G.depth == d)].iloc[0]
        out[8 * d] = (100 * r.dac_sfr, r.cmse, r.exact_per_sample)
    return out


def sel(p, d=4, ch=16):
    return S[(S.protocol == p) & (S.depth == d) & (S.chunk == ch)].set_index("config")


A4, B4, Bx4, C4, C2, B2 = sel("A"), sel("B"), sel("Bx"), sel("C"), sel("C", 2), sel("B", 2)
LAT = {c: (B4.loc[c, "ms"], "B") for c in ("geo", "lb", "lb_lip", "lb_sgn", "sbrq")}
LAT.update({c: (Bx4.loc[c, "ms"], "Bx") for c in ("b1", "sl_sgn", "sl_sgnU", "sl_sym", "sl_iso")})
# the two sessions agree on their anchors to within 5 %
for c in ("sbrq", "geo"):
    assert abs(Bx4.loc[c, "ms"] / B4.loc[c, "ms"] - 1) < 0.05, c
ROWS = [("head", r"\textit{Encoder (Stage-1 tokenizer)}"),
        ("row", r"\textbf{SBRQ (full)}", t2("SBRQ only (Stage-1 + SBRQ)"), "sbrq"),
        ("row", r"$-$ semantic term (geometry beam)", g3("geo_beam"), "geo"),
        ("row", r"$-$ path search ($B{=}1$)", t2("w/o path search (B = 1)"), "b1"),
        ("row", r"$-$ certificates", t2("w/o certificates (lazy exact)"), "lb"),
        ("row", r"only Lipschitz $\mathcal{C}$", g3("sbrq_bnb_lipschitz"), "lb_lip"),
        ("row", r"only lifted $\mathcal{L}$", g3("sbrq_bnb_lifted"), "lb_sgn"),
        ("head", r"\textit{Shortlist, labels on 16 candidates}"),
        ("row", r"signed proxy", t2("SBRQ shortlist, signed proxy (k = 16)"), "sl_sgn"),
        ("row", r"$-$ sign (symmetric)", t2("w/o signed proxy (symmetric, k = 16)"), "sl_sym"),
        ("row", r"isotropic bound", t2("sign-blind isotropic bound (k = 16)"), "sl_iso")]
gpu = env["gpu"].replace("NVIDIA GeForce ", "")
lines = [r"\begin{table}[t]", r"\centering",
         r"\caption{Ablation on navtest, mean of three seeds. SFR in \%, cMSE in m$^2$, Exact tests per input "
         r"(candidate--predicate pairs). ms: encoding time per input at 32 bits on the 2{,}048-input latency subset "
         r"(batches of 64, " + gpu + r"). $-$: component removed. The width-one row differs only when another level "
         r"follows.}",
         r"\label{tab:abl}", r"\footnotesize", r"\setlength{\tabcolsep}{1.8pt}",
         r"\begin{tabular}{lrrrrrr}", r"\toprule",
         r" & \multicolumn{3}{c}{SFR$\downarrow$} & \multicolumn{3}{c}{32 bits} \\",
         r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
         r"Configuration & 8 b & 16 b & 32 b & cMSE$\downarrow$ & Exact$\downarrow$ & ms$\downarrow$ \\"]
for item in ROWS:
    if item[0] == "head":
        lines += [r"\midrule", r"\multicolumn{7}{l}{" + item[1] + r"} \\"]
        continue
    _, lab, v, cfg = item
    f8 = f"{v[8][0]:.2f}" if 8 in v else "--"
    ex = v[32][2]
    assert abs(A4.loc[cfg, "exact"] - ex) < 0.051, (cfg, A4.loc[cfg, "exact"], ex)  # same inputs, same counts
    lines.append(f"{lab} & {f8} & {v[16][0]:.3f} & {v[32][0]:.3f} & {v[32][1]:.4f} & "
                 f"{'0' if ex == 0 else f'{ex:.1f}'} & {LAT[cfg][0]:.2f} \\\\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(ADD / "tab_ablation_latency.tex").write_text("\n".join(lines) + "\n")

# ---- compact certificate table (latency subset + boundary-critical inputs) ----
ncrit = int(C4.n.iloc[0])
full4 = ms("B", "full", 4)
CROWS = [("Fully labelled", "full"), ("Lower bound only", "lb"), (r"+ Lipschitz $\mathcal{C}$", "lb_lip"),
         (r"+ signed $\mathcal{L}$", "lb_sgn"), (r"\textbf{SBRQ} ($\mathcal{L}\cup\mathcal{C}$)", "sbrq")]
lines = [r"\begin{table}[t]", r"\centering",
         r"\caption{Sources of the speed-up at 32 bits (mean of three seeds; all rows return the same codes). Exact: "
         r"exact tests per input; ms: encoding time per input in batches of 64 (" + gpu + r"). Subset: the "
         r"2{,}048-input latency subset; critical: the " + f"{ncrit:,}".replace(",", "{,}") +
         r" navtest inputs within 0.42\,m of the drivable-area boundary. The geometry beam without labels takes "
         + f"{B4.loc['geo', 'ms']:.2f}" + r"\,ms.}",
         r"\label{tab:certlat}", r"\footnotesize", r"\setlength{\tabcolsep}{2.6pt}",
         r"\begin{tabular}{lrrrrr}", r"\toprule",
         r" & \multicolumn{3}{c}{Subset} & \multicolumn{2}{c}{Critical} \\",
         r"\cmidrule(lr){2-4}\cmidrule(l){5-6}",
         r"Search & Exact$\downarrow$ & ms$\downarrow$ & Speed-up$\uparrow$ & Exact$\downarrow$ & ms$\downarrow$ \\",
         r"\midrule"]
for lab, c in CROWS:
    if c == "full":
        lines.append(f"{lab} & {B4.loc['full', 'exact']:,.0f}".replace(",", "{,}") +
                     f" & {B4.loc['full', 'ms']:.1f} & 1$\\times$ & -- & -- \\\\")
        continue
    sp = (full4 / ms("B", c, 4)).mean()
    lines.append(f"{lab} & {B4.loc[c, 'exact']:.1f} & {B4.loc[c, 'ms']:.2f} & {sp:.0f}$\\times$ & "
                 f"{C4.loc[c, 'exact']:.1f} & {C4.loc[c, 'ms']:.2f} \\\\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(ADD / "tab_cert_latency.tex").write_text("\n".join(lines) + "\n")

# ---- supplementary table: all protocols and rates ----
SROWS = [("Geometry beam (no labels)", "geo"), ("Lower bound only", "lb"), (r"+ Lipschitz $\mathcal{C}$", "lb_lip"),
         (r"+ signed $\mathcal{L}$", "lb_sgn"), (r"SBRQ ($\mathcal{L}\cup\mathcal{C}$)", "sbrq"),
         ("Fully labelled", "full")]
lines = [r"\begin{table}[h]", r"\centering",
         r"\caption{Encoding time (ms per input, batches of 64, " + gpu + r", mean of three seeds and three repeats) "
         r"of the certified search by certificate set. Subset: 2{,}048-input latency subset (random batches). "
         r"Navtest: all 36{,}872 inputs in log order. Critical: inputs within 0.42\,m of the boundary.}",
         r"\label{tab:s_certlat}", r"\small", r"\begin{tabular}{lrrrrrrr}", r"\toprule",
         r" & \multicolumn{4}{c}{Subset} & Navtest & \multicolumn{2}{c}{Critical} \\",
         r"\cmidrule(lr){2-5}\cmidrule(lr){6-6}\cmidrule(l){7-8}",
         r"Search & 8 b & 16 b & 24 b & 32 b & 32 b & 16 b & 32 b \\", r"\midrule"]
for lab, c in SROWS:
    cells = []
    for d in (1, 2, 3, 4):
        x = S[(S.protocol == "B") & (S.config == c) & (S.depth == d) & (S.chunk == 16)]
        cells.append(f"{x.ms.iloc[0]:.3f}" if len(x) else "--")
    for p, d in (("A", 4), ("C", 2), ("C", 4)):
        x = S[(S.protocol == p) & (S.config == c) & (S.depth == d) & (S.chunk == 16)]
        cells.append(f"{x.ms.iloc[0]:.3f}" if len(x) else "--")
    lines.append(f"{lab} & " + " & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(ADD / "tab_supp_cert_latency.tex").write_text("\n".join(lines) + "\n")

for f in ("cert_latency_summary.csv", "cert_latency_decomposition.csv", "cert_latency_chunk.csv",
          "cert_latency_exact_tail.csv"):
    shutil.copy(T / f, ADD / f)
raw_dir = ADD / "raw"
raw_dir.mkdir(exist_ok=True)
for f in M.glob("cert_latency_*"):
    shutil.copy(f, raw_dir / f.name)

pd.set_option("display.width", 200)
print(S[(S.chunk == 16) & (S.depth == 4)][["protocol", "config", "n", "exact", "ms", "ms_sd_seeds", "ms_min_seed",
                                            "ms_max_seed", "max_rep_sd"]].round(4).to_string(index=False))
print(D.round(3).to_string(index=False))
print(CH.round(3).to_string())
print(prof.round(4).to_string(index=False))
print(ver.groupby("config")[["exact_mismatch", "max_abs_cmse_diff"]].max())
