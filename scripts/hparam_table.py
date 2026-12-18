"""Tables for the B / L sweep (D37, validation). Writes outputs/tables/hparam_bl_val.csv."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
rows = []
for B in (1, 2, 4, 8, 16):
    for d in (2, 4):
        v = json.load(open(ROOT / f"outputs/metrics/g3_hp_val_B{B}_d{d}_summary.json"))["methods"]["sbrq_bnb"]
        rows.append(dict(sweep="B", B=B, L=d, variable=False, bits=v["bits"], cmse=v["cmse"], ade=v["ade"],
                         sfr=100 * v["dac_sfr"], j=v["j_srd"], exact=v["exact_per_sample"], ms=v["ms_per_sample"]))
for Lm in (1, 2, 3, 4):
    f = ROOT / f"outputs/metrics/g3_hp_val_L{Lm}_lr1e-3"
    v = json.load(open(str(f) + "_summary.json"))["methods"]["sbrq_bnb"]
    d = pd.read_csv(str(f) + ".csv")
    rows.append(dict(sweep="L", B=8, L=Lm, variable=True, bits=float(d.bits.mean()), cmse=v["cmse"], ade=v["ade"],
                     sfr=100 * v["dac_sfr"], j=v["j_srd"], exact=v["exact_per_sample"], ms=v["ms_per_sample"],
                     mean_depth=float(d.depth.mean())))
df = pd.DataFrame(rows)
df.to_csv(ROOT / "outputs/tables/hparam_bl_val.csv", index=False)
print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# D20/D23 validation grids of the shortlist proxy (lam_b x sigma x kappa), post-D33 files; selection rule D20.
GRIDS = {"g3_tune_d33": "sbrq (kappa 0)", "g3_tune_abl_k25": "sbrq kappa 0.25", "g3_tune_abl_k50": "sbrq kappa 0.5",
         "g3_tune_abl_iso": "isotropic", "g3_tune_abl_t1": "taylor1", "g3_tune_abl_t2": "taylor2",
         "g3_tune_cps_d33": "sbrq_cps", "g3_tune": "sym_brq (pre-D33 file, no certificate)",
         "g3_tune_em": "em_beam (no certificate)"}
g = []
for stem, lab in GRIDS.items():
    for f in sorted((ROOT / "outputs/metrics").glob(f"{stem}_lb*_sg*_summary.json")):
        s = json.loads(f.read_text())
        for meth, v in s["methods"].items():
            if stem == "g3_tune" and meth != "sym_brq":
                continue
            g.append(dict(grid=lab, method=meth, lam_b=s["args"]["lam_b"], sigma=s["args"]["sigma"],
                          kappa=s["args"].get("kappa", 0.0), j=v["j_srd"], sfr=100 * v["dac_sfr"], cmse=v["cmse"],
                          exact=v["exact_per_sample"]))
G = pd.DataFrame(g)
G["selected_by_D20"] = G.groupby("grid").j.transform("min").eq(G.j)
G.to_csv(ROOT / "outputs/tables/hparam_proxy_val.csv", index=False)
print(G[G.selected_by_D20].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
