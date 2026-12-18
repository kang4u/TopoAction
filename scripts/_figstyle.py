"""Shared publication style for the paper figures.

Template facts (ieeeconf.cls v1.1, 10 pt option): column width 252 pt = 3.487 in, text width 516 pt = 7.140 in (TeX points),
captions and tables in 8 pt. Figures are built at the final width and included without scaling, so every text
element here is >= 8 pt (panel letters 8 pt bold). Colors: Okabe-Ito qualitative set, always paired with a marker
and/or line style so that the figures survive grayscale printing.
"""
import glob
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SC, FW = 252 / 72.27, 516 / 72.27  # \columnwidth, \textwidth (TeX pt) in inches: 3.487, 7.140
FS = 8.0

for _f in glob.glob("/usr/share/fonts/truetype/liberation/LiberationSerif-*.ttf"):
    fm.fontManager.addfont(_f)
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": FS, "axes.labelsize": FS, "axes.titlesize": FS,
    "legend.fontsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
    "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "axes.labelpad": 1.5, "axes.titlepad": 3,
    "lines.linewidth": 1.1, "lines.markersize": 4.0, "grid.linewidth": 0.4, "grid.color": "#d9d9d9",
    "legend.frameon": False, "legend.handlelength": 1.6, "legend.handletextpad": 0.4, "legend.columnspacing": 0.9,
    "legend.borderaxespad": 0.2, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "path",
    "savefig.dpi": 300,
})

# Okabe-Ito
BLUE, VERM, GREEN, PURPLE, ORANGE, SKY, YELLOW, BLACK = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00",
                                                         "#56B4E9", "#F0E442", "#000000")
GRAY, LGRAY, INK, MUTED = "#8c8c8c", "#e6e6e6", "#1a1a1a", "#595959"
DRIVABLE = "#ececec"  # fill of the drivable area in BEV plots

# one style per method, used by every figure (color, marker, line style, label)
METHOD = {
    "expert": dict(color=BLACK, marker="", ls="--", label="Expert"),
    "greedy": dict(color=BLUE, marker="o", ls="-", label="Greedy RVQ"),
    "geo_beam": dict(color=SKY, marker="s", ls="-", label="Geometry beam"),
    "sem_beam": dict(color=GREEN, marker="^", ls="-", label="Semantic beam"),
    "sym_brq": dict(color=PURPLE, marker="v", ls="-", label="Symmetric bound"),
    "sbrq": dict(color=ORANGE, marker="P", ls="-", label="Signed shortlist"),
    "em_beam": dict(color=GRAY, marker="X", ls="-", label="Exact-margin beam"),
    "em_full": dict(color=BLACK, marker="*", ls=":", label="Exact semantic search"),
    "sbrq_bnb": dict(color=VERM, marker="D", ls="-", label="SBRQ (ours)"),
}


def panel_label(ax, s, x=-0.02, y=1.02, **kw):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=FS, fontweight="bold", ha="left", va="bottom", **kw)


def save(fig, name, width):
    """Save PDF/PNG/SVG at the exact figure width (no tight bbox, so the PDF width equals the design width)."""
    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    w, h = fig.get_size_inches()
    assert abs(w - width) < 1e-6, (w, width)
    for ext in ("pdf", "png", "svg"):
        fig.savefig(out / f"{name}.{ext}")
    print(f"{name}: {w:.2f} x {h:.2f} in")
