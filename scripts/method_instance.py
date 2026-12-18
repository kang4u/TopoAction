"""Worked instance of the certified branch-and-bound for the method figure (Fig. 2c).

navtest sample #2492 (default; any index via argv), RVQ K256 seed 42, 8 bits (one level, 256 candidates), drivable-area predicate. For every
candidate: corner MSE D_geo, certificate outcome (union certificate with the D33 guard band, exactly as in
BeamSearcher._certify), exact label, J = D_geo + D_sem, and whether the lazy loop of sbrq_bnb evaluates it exactly
(terminal level: tau = best labelled J; uncertified candidates with D_geo <= tau are evaluated in increasing D_geo,
chunks of cfg.bnb_chunk). Cross-checks: the selected code equals argmin J over exact labels (em_full) and the code
returned by BeamSearcher(sbrq_bnb). Writes figures/data/fig_method_instance.csv.
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.run_sbrq_comparison import load_model  # noqa: E402
from topoaction.search.beam import BeamSearcher, SearchConfig  # noqa: E402
from topoaction.search.torch_geometry import EdgeBatch, certify_elements, corners_t  # noqa: E402

IDX = int(sys.argv[1]) if len(sys.argv) > 1 else 2492
bd = pickle.load(open(ROOT / "data/processed/bundle_test_all.pkl", "rb"))
model = load_model(ROOT / "checkpoints/rvq_K256_L4_s42/best.pt", torch.device("cpu"))
L, K = model.cfg.levels, model.cfg.codebook_size
traj = torch.as_tensor(bd["future"][IDX:IDX + 1])
eb = EdgeBatch(None, True, "cpu", segments=bd["dac_segs"][IDX:IDX + 1])
ref_c = corners_t(traj).reshape(1, 32, 2)
f = eb.features(ref_c)
y0 = bool((f["q"] > 0).all())
with torch.no_grad():
    codes = torch.zeros(K, L, dtype=torch.long)
    codes[:, 0] = torch.arange(K)
    poses = model.decode_latent(model.codes_to_latent(codes, torch.ones(K, dtype=torch.long)))
    cc = corners_t(poses).reshape(1, K, 32, 2)
    d_geo = (cc - ref_c[:, None]).pow(2).sum(-1).mean(-1)[0]
    b, valid = certify_elements(ref_c, cc, f, "union")
    flips_cert = (valid & (b < 0) & (f["q"][:, None] > 0)).any(-1)[0]
    all_cert = valid.all(-1)[0]
    lab_cert = (all_cert & ((f["q"][:, None] * torch.sign(b)) > 0).all(-1)[0]) & ~flips_cert
    decided = all_cert | flips_cert
    exact = (eb.exact_margin(cc.reshape(1, K * 32, 2)).reshape(K, 32) > 0).all(-1)
    greedy = int(model.greedy_encode(traj, 1)[0, 0])
assert bool((lab_cert[decided] == exact[decided]).all()), "certificate disagrees with exact label"
chunk = SearchConfig().bnb_chunk
known, lab = decided.clone(), lab_cert.clone()
evaluated = torch.zeros(K, dtype=torch.bool)
while True:
    j = torch.where(known, d_geo + (lab != y0).float(), torch.full_like(d_geo, float("inf")))
    tau = float(j.min())
    cand = ~known & (d_geo <= tau)
    if not cand.any():
        break
    order = torch.where(cand, d_geo, torch.full_like(d_geo, float("inf"))).argsort()[:chunk]
    order = order[torch.isfinite(d_geo[order]) & cand[order]]
    evaluated[order] = True
    lab[order] = exact[order]
    known[order] = True
J = d_geo + (exact != y0).float()
sel = int(torch.where(known, d_geo + (lab != y0).float(), torch.full_like(d_geo, float("inf"))).argmin())
assert sel == int(J.argmin()), "branch-and-bound != exact search"
cfg = SearchConfig(method="sbrq_bnb", beam=8, k_eval=16, depth=1, lam_b=0.01, sigma=0.1, cert="union")
out = BeamSearcher(model, cfg, [8] * L).search(traj, {"dac": eb, "red": EdgeBatch(None, False, "cpu",
                                                                         segments=bd["red_segs"][IDX:IDX + 1])})
print("searcher code", out["codes"][0].tolist() if "codes" in out else "n/a", "selected", sel, "greedy", greedy)
status = np.where(decided.numpy(), np.where(lab_cert.numpy(), "certified_keep", "certified_flip"),
                  np.where(evaluated.numpy(), "evaluated", "pruned"))
df = pd.DataFrame({"code": np.arange(K), "d_geo": d_geo.numpy(), "exact_inside": exact.numpy(),
                   "J": J.numpy(), "status": status, "is_greedy": np.arange(K) == greedy,
                   "is_selected": np.arange(K) == sel, "tau_final": tau, "sample": IDX})
(ROOT / "figures/data").mkdir(exist_ok=True)
df.to_csv(ROOT / "figures/data/fig_method_instance.csv", index=False)
print(df.status.value_counts().to_dict(), "tau", round(tau, 4), "y0", y0)
print(df[df.is_greedy | df.is_selected][["code", "d_geo", "exact_inside", "J", "status"]])
print("n exact", int(evaluated.sum()), "rank of selected by d_geo", int((d_geo < d_geo[sel]).sum()))
