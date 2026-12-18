"""Fig. 3 (single column): the semantic effect of a trajectory error is signed (navtest, drivable area).

(a) controlled perturbations of equal Euclidean norm alpha along the boundary normal of the binding predicate (toward,
    away) or tangent to it, smooth cubic drift, exact labels (outputs/metrics/rq2_directional_test.csv; report 05 §1);
(b) natural 16-bit greedy RVQ errors (seed 42), originally compliant trajectories with the binding element on an edge,
    binned by the boundary-normal component of the error at the binding corner, split by its sign
    (outputs/metrics/scsa_rvq_K256_L4_s42_test.csv; report 05 §3). x = median |normal error| of the bin.
Bands / bars: 95 % log-clustered bootstrap intervals (2,000 resamples).
Writes figures/fig_asymmetry.{pdf,png,svg} and figures/data/fig_asymmetry_{controlled,natural}.csv.
"""
import numpy as np
import pandas as pd

from _figstyle import FS, GRAY, GREEN, ORANGE, ROOT, SC, plt, save

RNG = np.random.default_rng(0)
NB = 2000
DIRS = {"toward": dict(color=ORANGE, marker="v", ls="-"), "away": dict(color=GREEN, marker="^", ls="-"),
        "tangent": dict(color=GRAY, marker="s", ls="--")}


def clustered_ci(df, key):
    """Flip rate with a 95 % log-clustered bootstrap interval; df has columns log, flip."""
    per = df.groupby("log").flip.agg(["sum", "size"])
    s, n = per["sum"].to_numpy(float), per["size"].to_numpy(float)
    w = RNG.multinomial(len(per), np.full(len(per), 1 / len(per)), size=NB)
    r = (w @ s) / (w @ n)
    return dict(key, rate=s.sum() / n.sum(), lo=np.quantile(r, 0.025), hi=np.quantile(r, 0.975), n=int(n.sum()))


R = pd.read_csv(ROOT / "outputs/metrics/rq2_directional_test.csv", usecols=["log", "pred", "alpha", "dir", "flip"])
R = R[R.pred == "dac"]
ctrl = pd.DataFrame([clustered_ci(g, {"alpha": a, "dir": d}) for (a, d), g in R.groupby(["alpha", "dir"])])
ctrl.to_csv(ROOT / "figures/data/fig_asymmetry_controlled.csv", index=False)

N = pd.read_csv(ROOT / "outputs/metrics/scsa_rvq_K256_L4_s42_test.csv")
N = N[(N.pred == "dac") & (N.depth == 2) & N.orig_label & N.bind_on_edge].copy()
N["flip"] = N.orig_label != N.recon_label
N["dir"] = np.where(N.normal_err > 0, "away", "toward")
N["bin"] = pd.cut(N.normal_err.abs(), [0, 0.02, 0.05, 0.1, 0.2, 0.5, 5])
nat = pd.DataFrame([clustered_ci(g, {"bin": str(b), "dir": d, "x": g.normal_err.abs().median()})
                    for (b, d), g in N.groupby(["bin", "dir"], observed=True)])
nat.to_csv(ROOT / "figures/data/fig_asymmetry_natural.csv", index=False)
share_toward = float((N[N.flip].dir == "toward").mean())

fig = plt.figure(figsize=(SC, 1.50))
ax = fig.add_axes((0.105, 0.245, 0.375, 0.70))
bx = fig.add_axes((0.610, 0.245, 0.375, 0.70))
for d, st in DIRS.items():
    s = ctrl[ctrl.dir == d].sort_values("alpha")
    ax.fill_between(s.alpha, 100 * s.lo, 100 * s.hi, color=st["color"], alpha=0.25, lw=0)
    ax.plot(s.alpha, 100 * s.rate, color=st["color"], marker=st["marker"], ls=st["ls"], ms=3.0, label=d)
    if d == "tangent":
        continue
    s = nat[nat.dir == d].sort_values("x")
    bx.errorbar(s.x, 100 * s.rate, yerr=[100 * (s.rate - s.lo), 100 * (s.hi - s.rate)], color=st["color"],
                marker=st["marker"], ls=st["ls"], ms=3.0, capsize=1.5, elinewidth=0.6, capthick=0.6)
for a in (ax, bx):
    a.set_xscale("log")
    a.set_ylabel("Flip rate (%)")
ax.set_xlabel(r"Perturbation norm $\alpha$ (m)")
bx.set_xlabel("|Normal error| (m)")
ax.set_xticks([0.01, 0.1, 1]); ax.set_xticklabels(["0.01", "0.1", "1"])
bx.set_xticks([0.01, 0.1, 1]); bx.set_xticklabels(["0.01", "0.1", "1"])
ax.set_ylim(0, 28); bx.set_ylim(0, 50)
ax.legend(loc="upper left", handlelength=1.4, labelspacing=0.2)
fig.text(0.005, 0.985, r"$\bf(a)$ controlled", fontsize=FS, ha="left", va="top")
fig.text(0.505, 0.985, r"$\bf(b)$ 16-bit RVQ errors", fontsize=FS, ha="left", va="top")
print(ctrl.round(4).to_string(index=False))
print(nat.round(4).to_string(index=False))
print("share of flips with a toward error:", round(share_toward, 4), "flips:", int(N.flip.sum()))
save(fig, "fig_asymmetry", SC)
