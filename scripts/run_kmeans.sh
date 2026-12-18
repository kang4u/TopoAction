#!/usr/bin/env bash
# D32: K-Means vocabulary baseline fits (CPU).
set -euo pipefail
cd "$(dirname "$0")/.."
for K in 256 1024 4096; do for s in 42 123 2026; do
  [ -f "checkpoints/kmeans_K${K}_s${s}.kmeans.pt" ] || OMP_NUM_THREADS=4 nice -n 10 ${PYTHON:-python} scripts/fit_kmeans.py \
    --K $K --seed $s >> outputs/logs/kmeans_fit.log 2>&1
done; done
