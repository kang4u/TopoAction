"""Fig. 4 (single column): flip rate against encoding latency at 16 and 32 bits (navtest).

SFR: outputs/tables/g3_test_summary.csv (mean of 3 tokenizer seeds; exact-margin beam and exact search at 32 bits:
seed 42). Latency: outputs/metrics/latency_bench.csv and latency_bench_greedy.csv (same 2,048-trajectory subset, batch
64, one GPU, mean of 3 repeats after warm-up; D26). Shortlist methods are shown at k = 4 (B = 4) and k = 16 (B = 8),
the two configurations that were timed. Writes figures/fig_tradeoff.{pdf,png,svg} and figures/data/fig_tradeoff.csv.
"""
import pandas as pd
from matplotlib.lines import Line2D

from _figstyle import FS, METHOD, ROOT, SC, plt, save

G = pd.read_csv(ROOT / "outputs/tables/g3_test_summary.csv")
LB = pd.read_csv(ROOT / "outputs/metrics/latency_bench.csv")
LG = pd.read_csv(ROOT / "outputs/metrics/latency_bench_greedy.csv")
lat = LB.groupby(["method", "depth", "k_eval", "cert"]).ms_per_sample.mean()
latg = LG.groupby("depth").ms_per_sample.mean()

ROWS = [("greedy", None), ("geo_beam", None), ("sem_beam", 4), ("sem_beam", 16), ("sym_brq", 4), ("sym_brq", 16),
        ("sbrq", 4), ("sbrq", 16), ("em_beam", None), ("em_full", None), ("sbrq_bnb", None)]
LABEL = {"greedy": "Greedy", "geo_beam": "Geometry beam", "sem_beam": "Semantic beam", "sym_brq": "Symmetric bound",
         "sbrq": "Signed shortlist", "em_beam": "Exact-margin beam", "em_full": "Exact search",
         "sbrq_bnb": "SBRQ (ours)"}
MS = {m: 4.2 for m in LABEL} | {"sbrq_bnb": 5.2, "em_full": 6.5}
MEC = {m: "white" for m in LABEL} | {"em_full": "black", "em_beam": METHOD["em_beam"]["color"]}
rows = []
for d in (2, 4):
    for m, k in ROWS:
        g = G[(G.method == m) & (G.depth == d) & (G.k_eval == (k if k else -1))]
        assert len(g) == 1, (m, k, d)
        if m == "greedy":
            ms = latg[d]
        elif m in ("sem_beam", "sym_brq", "sbrq"):
            ms = lat[(m, d, k, "union" if m == "sbrq" else "lifted")]
        elif m == "geo_beam":
            ms = lat[(m, d, 16, "lifted")]
        elif m in ("em_beam", "em_full"):
            ms = lat[(m, d)].iloc[0]
        else:
            ms = lat[(m, d, 16, "union")]
        rows.append({"bits": 8 * d, "method": m, "k": k or "", "ms": float(ms), "sfr": float(g.dac_sfr.iloc[0]),
                     "n_seeds": int(g.n_seeds.iloc[0])})
T = pd.DataFrame(rows)
T.to_csv(ROOT / "figures/data/fig_tradeoff.csv", index=False)

fig = plt.figure(figsize=(SC, 1.95))
axes = [fig.add_axes((0.115, 0.43, 0.395, 0.50)), fig.add_axes((0.595, 0.43, 0.395, 0.50))]
for ax, bits, tag in zip(axes, (16, 32), ("(a)", "(b)")):
    s = T[T.bits == bits]
    for m in dict.fromkeys(r[0] for r in ROWS):
        q = s[s.method == m].sort_values("ms")
        st = METHOD[m]
        big = m == "sbrq_bnb"
        ax.plot(q.ms, 100 * q.sfr, color=st["color"], marker=st["marker"], ls="-" if len(q) > 1 else "",
                ms=MS[m], mew=0.5, lw=0.9, zorder=5 if big else 3, mec=MEC[m])
    e, o = s[s.method == "em_full"].iloc[0], s[s.method == "sbrq_bnb"].iloc[0]
    ax.annotate("", xy=(o.ms * 1.5, 100 * o.sfr), xytext=(e.ms / 1.5, 100 * e.sfr),
                arrowprops=dict(arrowstyle="-|>", lw=0.6, color="black", mutation_scale=6, shrinkA=0, shrinkB=0))
    ax.text((o.ms * e.ms) ** 0.5, 100 * o.sfr * 1.22, f"{e.ms / o.ms:.0f}$\\times$ faster", fontsize=FS,
            ha="center", va="bottom")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(0.004, 150); ax.set_ylim(0.02, 3.5)
    ax.set_xticks([0.01, 0.1, 1, 10, 100]); ax.set_xticklabels(["0.01", "0.1", "1", "10", "100"])
    ax.set_yticks([0.03, 0.1, 0.3, 1, 3]); ax.set_yticklabels(["0.03", "0.1", "0.3", "1", "3"])
    ax.minorticks_off()
    ax.grid(True, which="major", lw=0.3, color="#e3e3e3", zorder=0)
    ax.set_xlabel("Latency (ms / trajectory)")
    fig.text(ax.get_position().x0 - 0.095, 0.985, rf"$\bf{tag}$ {bits} bits", fontsize=FS, ha="left", va="top")
axes[0].set_ylabel("Flip rate (%)")
handles = [Line2D([], [], color=METHOD[m]["color"], marker=METHOD[m]["marker"], ls="", ms=MS[m], mew=0.5,
                  mec=MEC[m], label=LABEL[m]) for m in dict.fromkeys(r[0] for r in ROWS)]
fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.53, -0.01), columnspacing=0.8,
           handletextpad=0.2, labelspacing=0.25)
print(T.assign(sfr=lambda x: (100 * x.sfr).round(3), ms=lambda x: x.ms.round(4)).to_string(index=False))
save(fig, "fig_tradeoff", SC)
