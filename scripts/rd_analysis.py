"""Rate-distortion table for the fixed-depth and adaptive-depth protocols (D35).

Fixed depth: g3_test_s*_d{1..4}_bnb summaries (rate 8d bits, no R_len). Adaptive: g3_vd_test_s*_lr* summaries (rate
includes R_len = 2). Distortion = corner MSE; J_SRD at lambda_r = 0 is corner MSE + DAC flip indicator, so the J column
is comparable across protocols only at the same lambda_r. Writes outputs/tables/rd_curves.csv.
"""
import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
rows = []
for s in (42, 123, 2026):
    for d in (1, 2, 3, 4):
        f = ROOT / f"outputs/metrics/g3_test_s{s}_d{d}_bnb_summary.json"
        if f.exists():
            m = json.load(open(f))["methods"]["sbrq_bnb"]
            rows.append(dict(kind="fixed", seed=s, depth=d, lam=np.nan, bits=8 * d,
                             cmse=m["cmse"], flip=m["dac_sfr"], J=m["cmse"] + m["dac_sfr"]))
for f in sorted(glob.glob(str(ROOT / "outputs/metrics/g3_vd_test_s*_lr*_summary.json"))):
    m1 = re.match(r"g3_vd_test_s(\d+)_lr(.+)_summary", Path(f).name)
    s, lam = int(m1.group(1)), float(m1.group(2))
    v = json.load(open(f))["methods"]["sbrq_bnb"]
    rows.append(dict(kind="adaptive", seed=s, depth=np.nan, lam=lam, bits=v["bits"],
                     cmse=v["cmse"], flip=v["dac_sfr"], J=v["cmse"] + v["dac_sfr"],
                     exact=v["exact_per_sample"]))
df = pd.DataFrame(rows)
df["key"] = df.apply(lambda r: f"fixed-{int(r.depth)}" if r.kind == "fixed" else f"lam-{r.lam:g}", axis=1)
agg = (df.groupby(["kind", "key"], dropna=False)
         .agg(n=("seed", "nunique"), bits=("bits", "mean"), cmse=("cmse", "mean"), flip=("flip", "mean"),
              J=("J", "mean"), cmse_sd=("cmse", "std"), bits_sd=("bits", "std"))
         .reset_index())
agg.to_csv(ROOT / "outputs/tables/rd_curves.csv", index=False)
print(agg.sort_values(["kind", "bits"]).to_string(index=False, float_format=lambda x: f"{x:.5f}"))
