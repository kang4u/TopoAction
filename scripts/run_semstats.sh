#!/usr/bin/env bash
# Train/val semantic statistics for the dataset table (spec §5.5). Test already done (reports/03).
# val = the val.txt sessions inside navtrain; the per-sample CSV is subset after the navtrain pass.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f outputs/metrics/semantics_navtrain.csv ] || nice -n 10 ${PYTHON:-python} scripts/semantic_stats.py --split navtrain --workers 6
${PYTHON:-python} - <<'PY'
import pandas as pd, numpy as np
df = pd.read_csv("outputs/metrics/semantics_navtrain.csv")
val = set(open("data/splits/val.txt").read().split())
train = set(open("data/splits/train.txt").read().split())
assert val | train == set(df.log.unique()), "session lists do not cover navtrain"
df[df.log.isin(val)].to_csv("outputs/metrics/semantics_val.csv", index=False)
df[df.log.isin(train)].to_csv("outputs/metrics/semantics_train.csv", index=False)
print("val", (df.log.isin(val)).sum(), "train", (df.log.isin(train)).sum())
PY
