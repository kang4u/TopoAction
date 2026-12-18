#!/usr/bin/env bash
# D30: oracle tokenization on the official navtest tokens + official PDM scoring. CPU encoding.
set -euo pipefail
cd "$(dirname "$0")/.."
if ! { [ -f data/processed/bundle_test_official.pkl ]; }; then
  echo "missing inputs: run the previous pipeline step first (docs/REPRODUCE.md)" >&2; exit 1
fi
enc() { OMP_NUM_THREADS=4 nice -n 10 ${PYTHON:-python} experiments/oracle_tokenization.py --device cpu "$@" >> outputs/logs/oracle_encode.log 2>&1; }
enc --ckpt checkpoints/rvq_K256_L4_s42/best.pt --name rvq_s42 --methods greedy,sbrq_bnb --depths 1,2,3,4
for s in 123 2026; do enc --ckpt checkpoints/rvq_K256_L4_s${s}/best.pt --name rvq_s${s} --methods greedy,sbrq_bnb --depths 1,2; done
enc --ckpt checkpoints/rvq_K256_L4_s42/best.pt --name rvq_s42 --methods geo_beam,sem_beam --depths 1,2,3,4
for f in outputs/downstream/oracle_expert.npz outputs/downstream/oracle_rvq_*.npz; do
  [ -f "${f%.npz}.pdms.csv" ] || nice -n 10 ${PYTHON:-python} scripts/score_official.py --traj "$f" --workers 6 \
    >> outputs/logs/oracle_score.log 2>&1
done
