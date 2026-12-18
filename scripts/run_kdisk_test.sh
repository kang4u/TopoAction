#!/usr/bin/env bash
# D36: K-Disks vocabulary baseline on test (spec §10.1). Fits on CPU first, then tests.
set -euo pipefail
cd "$(dirname "$0")/.."
for K in 256 1024 4096; do for s in 42 123 2026; do
  f="checkpoints/kdisks_K${K}_s${s}.kdisk.pt"
  [ -f "$f" ] || nice -n 10 ${PYTHON:-python} scripts/fit_kdisks.py --K $K --seed $s
done; done
BD=data/processed/bundle_test_all.pkl
for K in 256 1024 4096; do for s in 42 123 2026; do
  tag="test_kd${K}_s${s}"
  meth=greedy,sem_beam,sbrq_bnb; [ "$s" = 42 ] && meth=greedy,sem_beam,sbrq_bnb,em_full
  [ -f "outputs/metrics/g3_${tag}_summary.json" ] || ${PYTHON:-python} experiments/run_sbrq_comparison.py \
    --ckpt "checkpoints/kdisks_K${K}_s${s}.kdisk.pt" --bundle $BD --depth 1 --beam 8 --k-eval 16 --lam-b 0 \
    --sigma 0.1 --cert union --methods "$meth" --batch 64 --tag "$tag" > "outputs/logs/g3_${tag}.log" 2>&1
done; done
