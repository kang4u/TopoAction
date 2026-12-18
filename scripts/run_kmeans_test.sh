#!/usr/bin/env bash
# D32: K-Means vocabulary baseline on test (after the fits and after the memory-heavy em_full runs of D25).
set -euo pipefail
cd "$(dirname "$0")/.."
BD=data/processed/bundle_test_all.pkl
for K in 256 1024 4096; do for s in 42 123 2026; do
  tag="test_km${K}_s${s}"
  meth=greedy,sem_beam,sbrq_bnb; [ "$s" = 42 ] && meth=greedy,sem_beam,sbrq_bnb,em_full
  [ -f "outputs/metrics/g3_${tag}_summary.json" ] || ${PYTHON:-python} experiments/run_sbrq_comparison.py \
    --ckpt "checkpoints/kmeans_K${K}_s${s}.kmeans.pt" --bundle $BD --depth 1 --beam 8 --k-eval 16 --lam-b 0 \
    --sigma 0.1 --cert union --methods "$meth" --batch 64 --tag "$tag" > "outputs/logs/g3_${tag}.log" 2>&1
done; done
