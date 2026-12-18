"""Fig. 5 (single column): adaptive encoding depth under the same objective (navtest, RVQ K256).

(a) corner MSE against mean bits per trajectory for fixed depth (8/16/24/32 bits) and adaptive depth (lambda_r from 0
    to 2e-2, R_len = 2 bits), both encoded with the certified search; mean and s.d. over 3 seeds
    (outputs/tables/rd_curves.csv). Arrow: paired per-seed rate saving at the distortion of fixed 24 bits (linear
    interpolation between adjacent adaptive operating points of the same seed; figures/data/fig_rd_savings.csv);
(b) share of trajectories per selected depth at the three replicated operating points, pooled over the 3 seeds, from
    the per-trajectory outputs outputs/metrics/g3_vd_test_s{seed}_lr{tag}.csv.
Writes figures/fig_rd.{pdf,png,svg}, figures/data/fig_rd_curve.csv and figures/data/fig_rd_allocation.csv.
"""
import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, NullFormatter

from _figstyle import FS, GRAY, INK, METHOD, ROOT, SC, plt, save

d = pd.read_csv(ROOT / "outputs/tables/rd_curves.csv")
f = d[d.kind == "fixed"].sort_values("bits")
a = d[d.kind == "adaptive"].sort_values("bits")
LRS = [("0", 0.0, "0"), ("1e-3", 1e-3, r"$10^{-3}$"), ("1e-2", 1e-2, r"$10^{-2}$")]
rows = []
for tag, lr, _ in LRS:
    allp = pd.concat([pd.read_csv(ROOT / f"outputs/metrics/g3_vd_test_s{s}_lr{tag}.csv", usecols=["depth", "bits"])
                      for s in (42, 123, 2026)])
    rows.append({"lambda_r": lr, "mean_bits": float(allp.bits.mean()),
                 **{f"share_depth{k}_pct": 100 * float((allp.depth == k).mean()) for k in range(1, 5)}})
alloc = pd.DataFrame(rows)

# paired per-seed savings (same tokenizer seed for the fixed and the adaptive curve)
A, F = {}, {}
for fn in glob.glob(str(ROOT / "outputs/metrics/g3_vd_test_s*_lr*_summary.json")):
    sd, lam = re.match(r"g3_vd_test_s(\d+)_lr(.+)_summary", Path(fn).name).groups()
    v = json.load(open(fn))["methods"]["sbrq_bnb"]
    A.setdefault(int(sd), []).append((float(lam), v["bits"], v["cmse"]))
for sd in (42, 123, 2026):
    for dd in (2, 3, 4):
        F[(sd, dd)] = json.load(open(ROOT / f"outputs/metrics/g3_test_s{sd}_d{dd}_bnb_summary.json"))["methods"][
            "sbrq_bnb"]["cmse"]
sav = []
for sd, pts in A.items():
    pts = sorted((p for p in pts if p[0] > 0), key=lambda p: p[1])  # by rate
    B, C = np.array([p[1] for p in pts]), np.array([p[2] for p in pts])
    row = {"seed": sd, "eqrate16_cmse_adaptive": float(np.interp(16, B, C)), "eqrate16_cmse_fixed": F[(sd, 2)]}
    for dd in (2, 3):
        row[f"eqdist{8 * dd}_bits"] = float(np.interp(F[(sd, dd)], C[::-1], B[::-1]))
        row[f"eqdist{8 * dd}_saving_pct"] = 100 * (1 - row[f"eqdist{8 * dd}_bits"] / (8 * dd))
    row["min_cmse_lam_gt0"], row["bits_at_min"], row["fixed32_cmse"] = float(C.min()), float(B[C.argmin()]), F[(sd, 4)]
    assert F[(sd, 3)] >= C.min() and F[(sd, 2)] >= C.min()
    sav.append(row)
sav = pd.DataFrame(sav).sort_values("seed")
sav["eqrate16_reduction_pct"] = 100 * (1 - sav.eqrate16_cmse_adaptive / sav.eqrate16_cmse_fixed)
sav["gap_to_fixed32_pct"] = 100 * (sav.min_cmse_lam_gt0 / sav.fixed32_cmse - 1)
sav.to_csv(ROOT / "figures/data/fig_rd_savings.csv", index=False)
d.to_csv(ROOT / "figures/data/fig_rd_curve.csv", index=False)
alloc.to_csv(ROOT / "figures/data/fig_rd_allocation.csv", index=False)

fig = plt.figure(figsize=(SC, 1.55))
ax = fig.add_axes((0.125, 0.235, 0.40, 0.70))
bx = fig.add_axes((0.655, 0.235, 0.20, 0.70))
fx, ad = METHOD["geo_beam"] | {"color": GRAY}, METHOD["sbrq_bnb"]
ax.errorbar(f.bits, f.cmse, yerr=f.cmse_sd.fillna(0), color=GRAY, marker="s", ms=3.4, ls="--", lw=0.9, capsize=1.5,
            elinewidth=0.6, mec="white", mew=0.4)
assert (a.n == 3).all() and (f.n == 3).all()
ax.errorbar(a.bits, a.cmse, yerr=a.cmse_sd, color=ad["color"], marker="D", ms=3.4, lw=1.0, mec="white", mew=0.4,
            capsize=1.5, elinewidth=0.6)
ax.text(17.2, 0.050, "fixed depth\n(8 bits: %.3f)" % f[f.bits == 8].cmse.iloc[0], fontsize=FS, color=INK,
        ha="left", va="center")
ax.text(12.0, 0.0232, "adaptive", fontsize=FS, color=INK, ha="left", va="center")

# paired equal-distortion rate saving at the fixed 24-bit distortion (mean over seeds)
f24 = f[f.bits == 24].iloc[0]
b_eq = float(sav.eqdist24_bits.mean())
ax.annotate("", xy=(b_eq + 0.3, f24.cmse), xytext=(24 - 0.5, f24.cmse),
            arrowprops=dict(arrowstyle="-|>", lw=0.6, color=INK, mutation_scale=6, shrinkA=0, shrinkB=0))
ax.text(24.3, f24.cmse * 1.04, rf"$-${sav.eqdist24_saving_pct.mean():.0f}%", fontsize=FS,
        ha="left", va="bottom")
ax.set_yscale("log")
ax.set_yticks([0.025, 0.03, 0.04, 0.05, 0.06])
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_xticks([16, 24, 32])
ax.set_xlim(11.5, 33.8)
ax.set_ylim(0.0215, 0.068)
ax.set_xlabel("Mean bits per trajectory")
ax.set_ylabel(r"Corner MSE (m$^2$)")

SEQ = ["#c6dbef", "#6baed6", "#2171b5", "#08306b"]  # one hue, light -> dark = depth 1 -> 4
x = np.arange(len(alloc))
bottom = np.zeros(len(alloc))
for k in range(4):
    v = alloc[f"share_depth{k + 1}_pct"].to_numpy()
    bx.bar(x, v, bottom=bottom, color=SEQ[k], width=0.66, edgecolor="white", lw=0.6, label=rf"$l={k + 1}$")
    bottom += v
bx.set_xticks(x, [f"{t}\n{b:.1f}" for (_, _, t), b in zip(LRS, alloc.mean_bits)])
bx.set_xlabel(r"$\lambda_r$ / mean bits")
bx.set_ylabel("Trajectories (%)")
bx.set_ylim(0, 100)
bx.tick_params(axis="x", length=0)
h, lb = bx.get_legend_handles_labels()
bx.legend(h[::-1], lb[::-1], loc="center left", bbox_to_anchor=(1.0, 0.5), handlelength=0.9, labelspacing=0.3)
fig.text(0.005, 0.985, r"$\bf(a)$", fontsize=FS, ha="left", va="top")
fig.text(0.545, 0.985, r"$\bf(b)$", fontsize=FS, ha="left", va="top")
print(sav.round(4).to_string(index=False))
print(alloc.round(2).to_string(index=False))
save(fig, "fig_rd", SC)
