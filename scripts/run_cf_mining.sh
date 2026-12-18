#!/usr/bin/env bash
# D27: counterfactual pair mining for test (Prop. 1 check), val (P-CSQ tuning) and train (P-CSQ training).
set -euo pipefail
cd "$(dirname "$0")/.."
for sp in test val train; do
  [ -f "data/processed/cf_pairs_${sp}.pkl" ] || nice -n 19 ${PYTHON:-python} experiments/mine_counterfactual_pairs.py \
    --split "$sp" --workers 6 > "outputs/logs/cf_mining_${sp}.log" 2>&1
done
