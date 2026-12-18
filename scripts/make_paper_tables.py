"""LaTeX tables of the paper (v2), generated from the result CSVs (no hand-entered numbers).

Inputs : outputs/tables/g3_test_summary.csv (scripts/aggregate_g3.py), outputs/tables/table2_ablation.csv
         (scripts/table2_ablation.py), outputs/metrics/latency_bench*.csv (scripts/bench_latency*.py),
         outputs/tables/downstream_pdms.csv + outputs/metrics/downstream_comparisons.json (aggregate_downstream.py)
Outputs: outputs/latex/tab_main.tex (Table I), tab_ablation.tex (II), tab_vocab.tex (III), tab_downstream.tex (IV)
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "latex"
OUT.mkdir(parents=True, exist_ok=True)
G = pd.read_csv(ROOT / "outputs/tables/g3_test_summary.csv")
T = pd.read_csv(ROOT / "outputs/tables/table2_ablation.csv")
LB = pd.read_csv(ROOT / "outputs/metrics/latency_bench.csv")
LG = pd.read_csv(ROOT / "outputs/metrics/latency_bench_greedy.csv")
LAT = LB.groupby(["method", "depth", "k_eval", "cert"]).ms_per_sample.mean()
LATG = LG.groupby("depth").ms_per_sample.mean()
DAG = r"$^\dagger$"


def g3(method, k, d):
    r = G[(G.method == method) & (G.k_eval == k) & (G.depth == d)]
    assert len(r) == 1, (method, k, d)
    return r.iloc[0]


def latency(method, k, d):
    if method == "greedy":
        return LATG[d]
    if method in ("em_beam", "em_full"):
        return LAT[(method, d)].iloc[0]
    if method == "geo_beam":
        return LAT[(method, d, 16, "lifted")]
    cert = "union" if method in ("sbrq", "sbrq_bnb") else "lifted"
    return LAT[(method, d, 16 if k == -1 else k, cert)]


def rank_marks(values, lower=True):
    """Bold the best and underline the second-best distinct value (after rounding)."""
    distinct = sorted(set(values), reverse=not lower)
    best = distinct[0]
    second = distinct[1] if len(distinct) > 1 else None
    return [r"\textbf{%s}" if v == best else (r"\underline{%s}" if v == second else "%s") for v in values]


def num(x):
    return f"{x:,.0f}".replace(",", "{,}") if x >= 100 else (f"{x:.1f}" if x >= 1 else f"{x:.2f}")


# ---------------- Table I: main comparison ----------------
ROWS1 = [("Greedy RVQ", "greedy", -1, "none"), ("Geometry beam", "geo_beam", -1, "none"), None,
         ("Semantic beam", "sem_beam", 16, "top-16"), ("Symmetric bound", "sym_brq", 16, "top-16"),
         ("Signed shortlist", "sbrq", 16, "top-16"), None,
         ("Exact-margin beam", "em_beam", -1, "all"), ("Exact semantic search", "em_full", -1, "all"), None,
         (r"\textbf{SBRQ (ours)}", "sbrq_bnb", -1, "cert.")]
real = [r for r in ROWS1 if r]
cols = {}  # column -> list of rounded values in row order
for d in (1, 2, 3, 4):
    cols[f"sfr{d}"] = [round(100 * g3(m, k, d).dac_sfr, 2) for _, m, k, _ in real]
    cols[f"cmse{d}"] = [round(g3(m, k, d).cmse, 4) for _, m, k, _ in real]
cols["crit4"] = [round(100 * g3(m, k, 4).dac_sfr_crit, 2) for _, m, k, _ in real]
marks = {c: rank_marks(v) for c, v in cols.items()}
lines = [r"\begin{table*}[t]", r"\centering",
         r"\caption{Drivable-area flip rate and geometry on navtest (36{,}872 trajectories), mean of three tokenizer "
         r"seeds ($^\dagger$seed 42). SFR: flip rate (\%); cMSE: corner MSE (m$^2$); crit.: SFR on boundary-critical "
         r"trajectories (\%); Exact: exact corner evaluations per trajectory; ms: encoding latency per trajectory "
         r"(seed 42, one GPU). "
         r"Labels: candidates whose exact label enters the ranking (cert.: certified, or labelled exactly under the "
         r"bound). \textbf{Best}, \underline{second best}.}",
         r"\label{tab:main}", r"\footnotesize", r"\setlength{\tabcolsep}{3.1pt}",
         r"\begin{tabular}{ll" + "rr" * 3 + "rrrrr}", r"\toprule",
         r" & & \multicolumn{2}{c}{8 bits} & \multicolumn{2}{c}{16 bits} & \multicolumn{2}{c}{24 bits} & "
         r"\multicolumn{5}{c}{32 bits} \\",
         r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(l){9-13}",
         r"Encoder & Labels" + r" & SFR$\downarrow$ & cMSE$\downarrow$" * 3 +
         r" & SFR$\downarrow$ & crit.$\downarrow$ & cMSE$\downarrow$ & Exact$\downarrow$ & ms$\downarrow$ \\",
         r"\midrule"]
i = 0
for r in ROWS1:
    if r is None:
        lines.append(r"\midrule")
        continue
    lab, m, k, labels = r
    cells = []
    for d in (1, 2, 3, 4):
        dag = DAG if g3(m, k, d).n_seeds < 3 else ""
        cells.append(marks[f"sfr{d}"][i] % f"{cols[f'sfr{d}'][i]:.2f}" + dag)
        if d == 4:
            cells.append(marks["crit4"][i] % f"{cols['crit4'][i]:.2f}" + dag)
        cells.append(marks[f"cmse{d}"][i] % f"{cols[f'cmse{d}'][i]:.4f}" + dag)
    r4 = g3(m, k, 4)
    ex = r4.exact_per_sample
    cells += ["0" if ex == 0 else num(ex) + (DAG if r4.n_seeds < 3 else ""), num(latency(m, k, 4))]
    lines.append(f"{lab} & {labels} & " + " & ".join(cells) + r" \\")
    i += 1
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
(OUT / "tab_main.tex").write_text("\n".join(lines) + "\n")

# ---------------- Table II: ablation ----------------
def abl(key):
    r = T[T.row == key].set_index("bits")
    assert len(r), key
    return {b: (r.loc[b, "sfr"], r.loc[b, "cmse"], r.loc[b, "exact"]) for b in r.index}


def from_g3(method, k=-1):
    return {8 * d: (100 * g3(method, k, d).dac_sfr, g3(method, k, d).cmse, g3(method, k, d).exact_per_sample)
            for d in (1, 2, 4)}


ROWS2 = [
    ("head", r"\textit{Encoder (Stage-1 tokenizer)}"),
    ("row", r"\textbf{SBRQ (full)}", abl("SBRQ only (Stage-1 + SBRQ)")),
    ("row", r"$-$ semantic term (geometry beam)", from_g3("geo_beam")),
    ("row", r"$-$ path search ($B{=}1$)", abl("w/o path search (B = 1)")),
    ("row", r"$-$ certificates", abl("w/o certificates (lazy exact)")),
    ("row", r"only Lipschitz $\mathcal{C}$", from_g3("sbrq_bnb_lipschitz")),
    ("row", r"only lifted $\mathcal{L}$", from_g3("sbrq_bnb_lifted")),
    ("head", r"\textit{Shortlist, labels on 16 candidates}"),
    ("row", r"signed proxy", abl("SBRQ shortlist, signed proxy (k = 16)")),
    ("row", r"$-$ sign (symmetric)", abl("w/o signed proxy (symmetric, k = 16)")),
    ("row", r"isotropic bound", abl("sign-blind isotropic bound (k = 16)")),
    ("head", r"\textit{Stage-2 tokenizer training, SBRQ encoding}"),
    ("row", r"continued training (control)", abl("continued training + SBRQ")),
    ("row", r"$+$ P-CSQ", abl("w/o signed boundary loss (P-CSQ + SBRQ)")),
    ("row", r"$+$ P-CSQ $+$ $\mathcal{L}_{\mathrm{SB}}$", abl("P-CSQ + L_SB + SBRQ")),
]
lines = [r"\begin{table}[t]", r"\centering",
         r"\caption{Ablation on navtest, mean of three seeds. SFR in \%, cMSE in m$^2$, Exact per trajectory. "
         r"$-$: component removed. With one level, $B$ has no effect.}",
         r"\label{tab:abl}", r"\footnotesize", r"\setlength{\tabcolsep}{2.4pt}",
         r"\begin{tabular}{lrrrrr}", r"\toprule",
         r" & \multicolumn{3}{c}{SFR$\downarrow$} & \multicolumn{2}{c}{32 bits} \\",
         r"\cmidrule(lr){2-4}\cmidrule(l){5-6}",
         r"Configuration & 8 b & 16 b & 32 b & cMSE$\downarrow$ & Exact$\downarrow$ \\"]
for item in ROWS2:
    if item[0] == "head":
        lines += [r"\midrule", r"\multicolumn{6}{l}{" + item[1] + r"} \\"]
        continue
    _, lab, v = item
    f8 = f"{v[8][0]:.2f}" if 8 in v else "--"
    ex = v[32][2]
    lines.append(f"{lab} & {f8} & {v[16][0]:.3f} & {v[32][0]:.3f} & {v[32][1]:.4f} & "
                 f"{'0' if ex == 0 else f'{ex:.1f}'} \\\\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(OUT / "tab_ablation.tex").write_text("\n".join(lines) + "\n")

# ---------------- Table III: other vocabularies ----------------
lines = [r"\begin{table}[t]", r"\centering",
         r"\caption{SBRQ on one-level trajectory vocabularies (navtest, mean of three seeds). SFR in \%, ADE in m, "
         r"Exact per trajectory.}",
         r"\label{tab:vocab}", r"\footnotesize", r"\setlength{\tabcolsep}{3.0pt}",
         r"\begin{tabular}{lrrrrrr}", r"\toprule",
         r" & & \multicolumn{2}{c}{SFR$\downarrow$} & \multicolumn{2}{c}{ADE$\downarrow$} & \\",
         r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
         r"Vocabulary & $K$ & Greedy & SBRQ & Greedy & SBRQ & Exact \\", r"\midrule"]
for name, pre in (("K-Means", "km"), ("K-Disks", "kd")):
    for K in (256, 1024, 4096):
        g, s = g3(f"{pre}{K}_greedy", -1, 1), g3(f"{pre}{K}_sbrq_bnb", -1, 1)
        lines.append(f"{name if K == 256 else ''} & {K:,}".replace(",", "{,}") +
                     f" & {100 * g.dac_sfr:.2f} & \\textbf{{{100 * s.dac_sfr:.2f}}} & {g.ade:.3f} & {s.ade:.3f} & "
                     f"{s.exact_per_sample:.1f} \\\\")
    lines.append(r"\midrule")
g, s = g3("greedy", -1, 1), g3("sbrq_bnb", -1, 1)
lines.append(f"RVQ, 1 level & 256 & {100 * g.dac_sfr:.2f} & \\textbf{{{100 * s.dac_sfr:.2f}}} & {g.ade:.3f} & "
             f"{s.ade:.3f} & {s.exact_per_sample:.1f} \\\\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(OUT / "tab_vocab.tex").write_text("\n".join(lines) + "\n")

# ---------------- Table IV: downstream, official PDMS x 100 ----------------
D = pd.read_csv(ROOT / "outputs/tables/downstream_pdms.csv").set_index("name")
C = json.loads((ROOT / "outputs/metrics/downstream_comparisons.json").read_text())


def oracle(enc, d):
    seeds = (42, 123, 2026) if d <= 2 else (42,)
    return 100 * D.loc[[f"oracle_rvq_s{s}_{enc}_d{d}" for s in seeds], "pdms"].mean(), len(seeds)


def comp(a, b):
    c = [x for x in C if x["a"] == a and x["b"] == b]
    assert len(c) == 1, (a, b)
    return c[0]


def deltas(kind, d, seeds):
    out = []
    for s in seeds:
        a, b = ((f"oracle_rvq_s{s}_sbrq_bnb_d{d}", f"oracle_rvq_s{s}_greedy_d{d}") if kind == "oracle" else
                (f"policy_rvq_sbrq_d{d}_s{s}", f"policy_rvq_greedy_d{d}_s{s}"))
        c = comp(a, b)
        lo, hi = c["pdms_ci95"]
        assert lo * hi > 0, (a, b, lo, hi)  # every per-seed CI excludes zero
        out.append(100 * c["pdms_diff"])
    return sum(out) / len(out)


lines = [r"\begin{table}[t]", r"\centering",
         r"\caption{Official NAVSIM PDMS$\uparrow$ ($\times$100) on 12{,}110 navtest tokens (expert: 94.55). Oracle: "
         r"the expert trajectory is encoded and decoded. Policy: codes predicted from BEV features and ego status. "
         r"$\Delta$: SBRQ minus greedy, mean of the per-seed paired differences; the 95\,\% CI of every seed excludes "
         r"zero. $^\dagger$seed 42; other cells: mean of three seeds.}",
         r"\label{tab:down}", r"\footnotesize", r"\setlength{\tabcolsep}{4.0pt}",
         r"\begin{tabular}{lrrrr}", r"\toprule", r"Setting & Bits & Greedy & SBRQ & $\Delta$ \\", r"\midrule"]
for d in (1, 2, 3, 4):
    g, n = oracle("greedy", d)
    s, _ = oracle("sbrq_bnb", d)
    dag = "" if n == 3 else DAG
    dl = deltas("oracle", d, (42, 123, 2026) if n == 3 else (42,))
    lines.append(f"{'Oracle' if d == 1 else ''} & {8 * d} & {g:.2f}{dag} & \\textbf{{{s:.2f}}}{dag} & "
                 f"${dl:+.2f}${dag} \\\\")
lines.append(r"\midrule")
for d in (1, 2):
    g = 100 * D.loc[[f"policy_rvq_greedy_d{d}_s{s}" for s in (42, 123, 2026)], "pdms"].mean()
    s_ = 100 * D.loc[[f"policy_rvq_sbrq_d{d}_s{s}" for s in (42, 123, 2026)], "pdms"].mean()
    dl = deltas("policy", d, (42, 123, 2026))
    bg, bs = (r"\textbf{", "}") if g > s_ else ("", "")
    ss, se = (r"\textbf{", "}") if s_ > g else ("", "")
    lines.append(f"{'Policy' if d == 1 else ''} & {8 * d} & {bg}{g:.2f}{bs} & {ss}{s_:.2f}{se} & ${dl:+.2f}$ \\\\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(OUT / "tab_downstream.tex").write_text("\n".join(lines) + "\n")
for f in ("tab_main", "tab_ablation", "tab_vocab", "tab_downstream"):
    print((OUT / f"{f}.tex").read_text())
