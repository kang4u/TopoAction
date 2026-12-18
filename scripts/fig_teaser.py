"""Fig. 1 (single column, page 1).

(a) navtest #32498, RVQ K256 seed 42, 8 bits: signed drivable-area margin of the vehicle footprint (min over the four
    corners) at every future pose, for the expert trajectory, the greedy RVQ code and the SBRQ code. Both codes have
    almost the same geometric error; their errors point in opposite directions relative to the road edge.
(b) navtest, mean of 3 tokenizer seeds: drivable-area flip rate against corner MSE at 8/16/24/32 bits
    (outputs/tables/g3_test_summary.csv; 24-32-bit exact search is seed 42 only, SBRQ is identical to it).
Writes figures/fig_teaser.{pdf,png,svg}, figures/data/fig_teaser_case.csv, figures/data/fig_teaser_rate.csv.
"""
import pickle
import sys

import numpy as np
import pandas as pd
import torch

from _figstyle import FS, INK, METHOD, MUTED, ROOT, SC, plt, save

sys.path.insert(0, str(ROOT))
from experiments.run_sbrq_comparison import load_model  # noqa: E402
from topoaction.search.beam import BeamSearcher, SearchConfig  # noqa: E402
from topoaction.search.torch_geometry import EdgeBatch, corners_t  # noqa: E402

IDX, DEPTH = 32498, 1
bd = pickle.load(open(ROOT / "data/processed/bundle_test_all.pkl", "rb"))
model = load_model(ROOT / "checkpoints/rvq_K256_L4_s42/best.pt", torch.device("cpu"))
L = model.cfg.levels
traj = torch.as_tensor(bd["future"][IDX:IDX + 1])
regions = {"dac": EdgeBatch(None, True, "cpu", segments=bd["dac_segs"][IDX:IDX + 1]),
           "red": EdgeBatch(None, False, "cpu", segments=bd["red_segs"][IDX:IDX + 1])}
with torch.no_grad():
    c = model.greedy_encode(traj, DEPTH)
    greedy = model.decode_latent(model.codes_to_latent(torch.nn.functional.pad(c, (0, L - DEPTH), value=0),
                                                       torch.full((1,), DEPTH, dtype=torch.long)))
    cfg = SearchConfig(method="sbrq_bnb", beam=8, k_eval=16, depth=DEPTH, cert="union")
    sbrq = BeamSearcher(model, cfg, [8] * L).search(traj, regions)["recon"]
rows = []
for name, P in (("expert", traj), ("greedy", greedy), ("sbrq_bnb", sbrq)):
    M = regions["dac"].exact_margin(corners_t(P).reshape(1, 32, 2))[0].numpy().reshape(8, 4)
    ade = float(torch.linalg.norm(P[0, :, :2] - traj[0, :, :2], dim=-1).mean())
    for t in range(8):
        rows.append({"sample": IDX, "bits": 8 * DEPTH, "trajectory": name, "t_s": 0.5 * (t + 1),
                     "margin_m": float(M[t].min()), "ade_m": ade, "inside": bool(M.min() > 0)})
case = pd.DataFrame(rows)
case.to_csv(ROOT / "figures/data/fig_teaser_case.csv", index=False)

G = pd.read_csv(ROOT / "outputs/tables/g3_test_summary.csv")
rate = G[G.method.isin(["greedy", "geo_beam", "sbrq_bnb"])][["method", "depth", "cmse", "dac_sfr", "n_seeds"]]
rate = rate.assign(bits=8 * rate.depth).sort_values(["method", "depth"])
rate.to_csv(ROOT / "figures/data/fig_teaser_rate.csv", index=False)

fig = plt.figure(figsize=(SC, 1.62))
ax = fig.add_axes((0.105, 0.215, 0.27, 0.72))
bx = fig.add_axes((0.640, 0.215, 0.255, 0.72))

# (a) margin profile
ax.axhspan(-10, 0, color="#f0f0f0", lw=0, zorder=0)
ax.axhline(0, color=INK, lw=0.8, zorder=1)
ax.text(0.40, -0.8, "off-road", fontsize=FS, color=MUTED, ha="left", va="top")
lab = {"expert": "Expert", "greedy": r"Greedy $\times$", "sbrq_bnb": r"SBRQ $\checkmark$"}
for name in ("expert", "greedy", "sbrq_bnb"):
    s = case[case.trajectory == name]
    st = METHOD[name]
    ax.plot(s.t_s, 100 * s.margin_m, color=st["color"], ls=st["ls"], marker=st["marker"] or None, ms=2.6,
            lw=1.0, zorder=3)
    ax.text(4.2, 100 * s.margin_m.iloc[-1], lab[name], fontsize=FS, ha="left", va="center", color=INK)
ax.set_xlim(0.3, 4.1); ax.set_ylim(-7, 35)
ax.spines["right"].set_visible(False)
ax.set_xticks([1, 2, 3, 4])
ax.set_xlabel("Time (s)")
ax.set_ylabel("Margin to road edge (cm)")

# (b) flip rate against rate: rate improves geometry, not semantics
for name in ("greedy", "sbrq_bnb"):
    s = rate[rate.method == name]
    st = METHOD[name]
    bx.plot(s.bits, 100 * s.dac_sfr, color=st["color"], ls=st["ls"], marker=st["marker"], ms=3.2, lw=1.0)
g = rate[rate.method == "greedy"].set_index("bits")
sb = rate[rate.method == "sbrq_bnb"].set_index("bits")
bx.text(33, 100 * g.dac_sfr[32], "Greedy", fontsize=FS, ha="left", va="center")
bx.text(33, 100 * sb.dac_sfr[32], "SBRQ", fontsize=FS, ha="left", va="center")
bx.text(22, 0.55, f"cMSE $\\div${g.cmse[8] / g.cmse[32]:.0f}\nflips $\\div${g.dac_sfr[8] / g.dac_sfr[32]:.0f}",
        fontsize=FS, ha="center", va="center")
bx.annotate("", xy=(32, 100 * sb.dac_sfr[32] * 1.25), xytext=(32, 100 * g.dac_sfr[32] / 1.25),
            arrowprops=dict(arrowstyle="-|>", lw=0.6, color=INK, mutation_scale=6, shrinkA=0, shrinkB=0))
bx.text(31, 0.09, f"$\\div${g.dac_sfr[32] / sb.dac_sfr[32]:.0f}",
        fontsize=FS, ha="right", va="center")
bx.set_yscale("log")
bx.set_xlim(5, 32.5); bx.set_ylim(0.015, 10)
bx.spines["right"].set_visible(False)
bx.set_xticks([8, 16, 24, 32])
bx.set_yticks([0.03, 0.1, 0.3, 1, 3])
bx.set_yticklabels(["0.03", "0.1", "0.3", "1", "3"])
bx.minorticks_off()
bx.set_xlabel("Rate (bits)")
bx.set_ylabel("Flip rate (%)")
fig.text(0.005, 0.985, r"$\bf(a)$", fontsize=FS, ha="left", va="top")
fig.text(0.515, 0.985, r"$\bf(b)$", fontsize=FS, ha="left", va="top")
print(case.groupby("trajectory").agg(min_margin=("margin_m", "min"), ade=("ade_m", "first")))
print(rate.to_string(index=False))
save(fig, "fig_teaser", SC)
