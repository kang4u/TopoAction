#!/usr/bin/env bash
# Evaluate semantic distortion (RQ1) for every trained RVQ checkpoint on the test split; skips finished ones.
set -euo pipefail
cd "$(dirname "$0")/.."
for K in 16 64 256; do
  for s in 42 123 2026; do
    f="outputs/metrics/scsa_rvq_K${K}_L4_s${s}_test.csv"
    [ -f "$f" ] && continue
    ${PYTHON:-python} experiments/run_scsa_validation.py --ckpt "checkpoints/rvq_K${K}_L4_s${s}/best.pt" \
      --split test --workers 8 > "outputs/logs/scsa_K${K}_s${s}_test.log" 2>&1
  done
done
