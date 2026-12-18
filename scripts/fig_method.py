"""Fig. 2 (full width): the SBRQ encoder.

(a) schematic of one level of the certified search (no data);
(b) geometry of the two element certificates (schematic, no data);
(c) worked instance: navtest #2492, RVQ K256 seed 42, 8 bits, all 256 level-1 candidates placed by corner MSE and by
    what the search knows about their label, from figures/data/fig_method_instance.csv (scripts/method_instance.py).
Writes figures/fig_method.{pdf,png,svg}.
"""
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

from _figstyle import BLUE, FS, FW, GRAY, GREEN, INK, LGRAY, MUTED, ROOT, VERM, plt, save

H = 1.62
fig = plt.figure(figsize=(FW, H))
TOP = H - 0.20                      # baseline of the panel titles
PA = (0.03, 0.03, 2.84, TOP - 0.06)
PB = (3.02, 0.03, 1.62, TOP - 0.06)
PC = (5.27, 0.33, 1.86, TOP - 0.42)


def ax_in(box):
    x, y, w, h = box
    return fig.add_axes((x / FW, y / H, w / FW, h / H))


def title(x, s):
    fig.text(x / FW, (H - 0.03) / H, s, fontsize=FS, ha="left", va="top")


# ------------------------------------------------------------------ (a) certified search, one residual level
a = ax_in(PA)
W, Hh = PA[2], PA[3]
a.set_xlim(0, W); a.set_ylim(0, Hh); a.axis("off")
title(0.03, r"$\bf(a)$ Certified search at residual level $k$")


def box(x, y, w, h, text, ec=INK, lw=0.7, fc="white"):
    a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.04", fc=fc, ec=ec, lw=lw))
    a.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=FS, linespacing=1.1)


def arrow(p, q, color=INK, cs="arc3", ls="-"):
    a.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=6, color=color, lw=0.7, ls=ls,
                                connectionstyle=cs, shrinkA=0, shrinkB=0))


yT, hB = 0.86, 0.40                      # top row: centre line and box height
box(0.06, yT - hB / 2, 0.60, hB, "Expand\n" + r"$B\times K$ codes")
box(0.88, yT - hB / 2, 0.60, hB, "Certify\n" + r"$\mathcal{C}\cup\mathcal{L}$")
box(2.26, 0.26, 0.58, yT + hB / 2 - 0.26, "Rank\nby $J$,\nkeep\nbest $B$")
arrow((0.66, yT), (0.88, yT))
# certified outcomes go straight to ranking
arrow((1.48, yT), (2.26, yT))
a.text(1.87, yT + 0.05, r"certified", ha="center", va="bottom", fontsize=FS, color=INK)
a.text(1.87, yT - 0.05, r"keep $\checkmark$ / flip $\times$", ha="center", va="top", fontsize=FS, color=INK)
# undecided candidates: lazy exact evaluation under the bound J >= D_geo
box(0.88, 0.20, 1.24, 0.34, r"exact label if $D_{\mathrm{geo}}\leq\tau_B$" + "\n" +
    r"else pruned ($J\geq D_{\mathrm{geo}}>\tau_B$)", ec=BLUE)
arrow((1.18, yT - hB / 2), (1.18, 0.54), color=BLUE)
a.text(1.14, 0.60, "undecided", ha="right", va="center", fontsize=FS, color=INK)
arrow((2.12, 0.37), (2.26, 0.37), color=BLUE)
# loop to the next level
a.plot([2.55, 2.55, 0.36], [yT + hB / 2, 1.24, 1.24], color=INK, lw=0.7, solid_capstyle="butt")
arrow((0.36, 1.24), (0.36, yT + hB / 2))
a.text(1.46, 1.27, r"beam to level $k{+}1$", ha="center", va="bottom", fontsize=FS, color=MUTED)
a.text(0.06, 0.06, r"output: terminal of minimal $J$ over all depths $l$", ha="left", va="center",
       fontsize=FS, color=INK)

# ------------------------------------------------------------------ (b) certificate geometry (schematic)
b = ax_in(PB)
title(3.02, r"$\bf(b)$ Element certificates")
X0, X1, Y0, Y1 = -1.05, 1.05, -0.82, 1.06
b.set_xlim(X0, X1); b.set_ylim(Y0, Y1); b.set_aspect("equal"); b.axis("off")
c = np.array([0.0, 0.12])
m, r = 0.40, 0.74
ye = c[1] - m
b.add_patch(Polygon([[X0, ye], [X1, ye], [X1, Y1], [X0, Y1]], fc="#f0f0f0", ec="none", zorder=0))
b.plot([X0, X1], [ye, ye], color=INK, lw=1.3, zorder=2)
b.text(X1, Y0 + 0.03, "off-road", ha="right", va="bottom", fontsize=FS, color=MUTED)
b.text(X1, Y1 - 0.04, "drivable", ha="right", va="top", fontsize=FS, color=MUTED)
# second boundary feature, tangent to the affine-domain disk
u = np.array([np.cos(np.deg2rad(128)), np.sin(np.deg2rad(128))])
t = np.array([-u[1], u[0]])
p0 = c + r * u
seg = np.array([p0 - 0.55 * t, p0 + 0.30 * t])
b.plot(seg[:, 0], seg[:, 1], color=INK, lw=1.3, zorder=2)
b.plot([c[0], p0[0]], [c[1], p0[1]], color=BLUE, lw=0.6, zorder=3)
b.text(*((c + p0) / 2 + [0.07, 0.03]), r"$r$", fontsize=FS, color=INK, ha="left", va="center")
b.add_patch(Circle(c, m, fill=False, ec=GREEN, lw=0.9, ls="--", zorder=3))
b.add_patch(Circle(c, r, fill=False, ec=BLUE, lw=0.9, ls=":", zorder=3))
# margin m and normal n
b.annotate("", xy=(c[0], ye), xytext=c, arrowprops=dict(arrowstyle="<->", lw=0.6, color=INK, shrinkA=0, shrinkB=0))
b.text(c[0] + 0.04, (c[1] + ye) / 2, r"$m$", fontsize=FS, ha="left", va="center")
b.annotate("", xy=(-0.88, ye + 0.28), xytext=(-0.88, ye),
           arrowprops=dict(arrowstyle="-|>", lw=0.8, color=INK, mutation_scale=6, shrinkA=0, shrinkB=0))
b.text(-0.84, ye + 0.17, r"$n$", fontsize=FS, ha="left", va="center")
b.text(*(c + m * np.array([np.cos(np.deg2rad(20)), np.sin(np.deg2rad(20))]) + [0.03, 0.03]), r"$\mathcal{C}$",
       fontsize=FS, color=GREEN, ha="left", va="bottom")
b.text(*(c + r * np.array([np.cos(np.deg2rad(72)), np.sin(np.deg2rad(72))]) + [0.03, 0.02]), r"$\mathcal{L}$",
       fontsize=FS, color=BLUE, ha="left", va="bottom")
# equal-norm displacements of opposite sign
ang = np.deg2rad(-125)
d = 0.62 * np.array([np.cos(ang), np.sin(ang)])
for v, col, s, off in ((d, VERM, r"$\Delta p\ \times$", (-0.02, -0.10)),
                       (-d, GREEN, r"$-\Delta p\ \checkmark$", (0.04, 0.02))):
    b.annotate("", xy=c + v, xytext=c, arrowprops=dict(arrowstyle="-|>", lw=1.0, color=col, mutation_scale=7,
                                                       shrinkA=0, shrinkB=0), zorder=6)
    b.text(*(c + v + np.array(off)), s, fontsize=FS, color=INK, ha="left" if v[0] > 0 else "right", va="center")
b.plot(*c, "o", color=INK, ms=3.2, zorder=7)
b.text(c[0] - 0.06, c[1] + 0.03, r"$c$", fontsize=FS, ha="right", va="bottom")

# ------------------------------------------------------------------ (c) worked instance
D = pd.read_csv(ROOT / "figures/data/fig_method_instance.csv")
tau0 = float(D.loc[D.status.str.startswith("certified"), "J"].min())  # tau_B before any exact evaluation
cx = ax_in(PC)
title(4.88, r"$\bf(c)$ One trajectory: 256 candidates")
lane = {"certified_keep": 2, "evaluated": 2, "certified_flip": 1, "pruned": 0}
sty = {"pruned": dict(marker="o", s=7, fc=LGRAY, ec=GRAY, lw=0.3),
       "certified_flip": dict(marker="x", s=13, c=VERM, lw=0.8),
       "certified_keep": dict(marker="o", s=16, c=GREEN, ec="white", lw=0.4),
       "evaluated": dict(marker="D", s=14, c=BLUE, ec="white", lw=0.4)}
rng = np.random.default_rng(0)
cx.add_patch(Rectangle((tau0, -0.5), 1e4, 3.0, fc="#f3f3f3", ec="none", zorder=0))
for k, kw in sty.items():
    s = D[D.status == k]
    y = lane[k] + rng.uniform(-0.22, 0.22, len(s)) * (k in ("pruned", "certified_flip"))
    cx.scatter(s.d_geo, y, zorder=3, **kw)
cx.axvline(tau0, color=INK, lw=0.7, ls="--", zorder=2)
cx.text(tau0 * 1.15, -0.36, r"$\tau_B$", fontsize=FS, ha="left", va="center")
g, s = D[D.is_greedy].iloc[0], D[D.is_selected].iloc[0]
cx.annotate("greedy", (g.d_geo, 1), xytext=(g.d_geo, 0.30), fontsize=FS, ha="center", va="center",
            arrowprops=dict(arrowstyle="-", lw=0.5, color=INK, shrinkA=1, shrinkB=3))
cx.annotate("selected", (s.d_geo, 2), xytext=(0.55, 2.45), fontsize=FS, ha="left", va="center",
            arrowprops=dict(arrowstyle="-", lw=0.5, color=INK, shrinkA=1, shrinkB=3,
                            connectionstyle="arc3,rad=0.25"))
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
cx.legend(handles=[(Line2D([], [], ls="", marker="o", color=GREEN, ms=4),
                    Line2D([], [], ls="", marker="x", color=VERM, ms=4, mew=0.8)),
                   Line2D([], [], ls="", marker="D", color=BLUE, ms=3.6)],
          labels=["certificate", "exact"], handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)},
          loc="upper right", bbox_to_anchor=(0.99, 0.80), ncol=1, handletextpad=0.1, labelspacing=0.15,
          borderaxespad=0.0)
cx.set_xscale("log")
cx.set_xlim(0.05, 3000)
cx.set_ylim(-0.55, 2.7)
n = D.status.value_counts()
cx.set_yticks([2, 1, 0])
cx.set_yticklabels([f"keep ({n['certified_keep'] + n['evaluated']})", f"flip ({n['certified_flip']})",
                    f"pruned ({n['pruned']})"])
cx.tick_params(axis="y", length=0)
cx.spines["left"].set_visible(False)
cx.set_xlabel(r"Corner MSE $D_{\mathrm{geo}}$ (m$^2$)")
print("tau0", tau0, "tau_final", float(D.tau_final.iloc[0]), n.to_dict())
save(fig, "fig_method", FW)
