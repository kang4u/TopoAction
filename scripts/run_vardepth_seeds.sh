#!/usr/bin/env bash
# D35 (seed fix): the first sweep accidentally used the seed-42 tokenizer for seeds 123/2026, so those six runs were
# identical duplicates (moved to outputs/metrics/pre_vd_seedfix/). Re-run with the matching per-seed tokenizer.
set -euo pipefail
cd "$(dirname "$0")/.."
BD=data/processed/bundle_test_all.pkl
for s in 123 2026; do for lr in 0 1e-3 1e-2; do
  tag="vd_test_s${s}_lr${lr}"
  [ -f "outputs/metrics/g3_${tag}_summary.json" ] && continue
  ${PYTHON:-python} experiments/run_sbrq_comparison.py --ckpt "checkpoints/rvq_K256_L4_s${s}/best.pt" --bundle $BD \
    --depth 4 --beam 8 --k-eval 16 --lam-s 1.0 --lam-b 0.01 --lam-r "$lr" --sigma 0.1 --cert union \
    --methods sbrq_bnb --variable-depth --batch 64 --tag "$tag" > "outputs/logs/g3_${tag}.log" 2>&1
done; done
