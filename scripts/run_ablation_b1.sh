#!/usr/bin/env bash
# D38: "w/o path search" = sbrq_bnb with beam 1 on test, 3 seeds, depth 2 and 4.
set -euo pipefail
cd "$(dirname "$0")/.."
BD=data/processed/bundle_test_all.pkl
for s in 42 123 2026; do for d in 2 4; do
  tag="test_s${s}_d${d}_bnbB1"
  [ -f "outputs/metrics/g3_${tag}_summary.json" ] || ${PYTHON:-python} experiments/run_sbrq_comparison.py \
    --ckpt "checkpoints/rvq_K256_L4_s${s}/best.pt" --bundle $BD --depth $d --beam 1 --k-eval 16 --lam-b 0.01 \
    --sigma 0.1 --cert union --methods sbrq_bnb --batch 64 --tag "$tag" > "outputs/logs/g3_${tag}.log" 2>&1
done; done
