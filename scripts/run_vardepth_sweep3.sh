#!/usr/bin/env bash
# Paper v2 (2026-12-07): dense lambda_r sweep of the adaptive-depth certified search for seeds 123 and 2026, so that the
# rate-distortion curve and the equal-distortion comparison are paired per seed (seed 42 already has all 8 points).
set -euo pipefail
cd "$(dirname "$0")/.."
BD=data/processed/bundle_test_all.pkl
for s in 123 2026; do for lr in 2e-4 5e-4 2e-3 5e-3 2e-2; do
  tag="vd_test_s${s}_lr${lr}"
  [ -f "outputs/metrics/g3_${tag}_summary.json" ] && continue
  ${PYTHON:-python} experiments/run_sbrq_comparison.py --ckpt "checkpoints/rvq_K256_L4_s${s}/best.pt" --bundle $BD \
    --depth 4 --beam 8 --k-eval 16 --lam-s 1.0 --lam-b 0.01 --lam-r "$lr" --sigma 0.1 --cert union \
    --methods sbrq_bnb --variable-depth --batch 64 --tag "$tag" > "outputs/logs/g3_${tag}.log" 2>&1
done; done
