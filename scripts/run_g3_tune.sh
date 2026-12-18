#!/usr/bin/env bash
# D20 tuning grid on val; skips finished tags.
set -euo pipefail
cd "$(dirname "$0")/.."
CK=checkpoints/rvq_K256_L4_s42/best.pt
BD=data/processed/bundle_val_4000.pkl
for lb in 0.01 0.05 0.2; do
  for sg in 0.05 0.1 0.3; do
    tag="tune_lb${lb}_sg${sg}"
    [ -f "outputs/metrics/g3_${tag}_summary.json" ] || ${PYTHON:-python} experiments/run_sbrq_comparison.py --ckpt $CK \
      --bundle $BD --depth 2 --beam 4 --k-eval 4 --lam-b $lb --sigma $sg --methods sym_brq,sbrq --tag $tag \
      > outputs/logs/g3_${tag}.log 2>&1
    tag="tune_em_lb${lb}_sg${sg}"
    [ -f "outputs/metrics/g3_${tag}_summary.json" ] || ${PYTHON:-python} experiments/run_sbrq_comparison.py --ckpt $CK \
      --bundle $BD --depth 2 --beam 4 --k-eval 4 --lam-b $lb --sigma $sg --methods em_beam --tag $tag \
      > outputs/logs/g3_${tag}.log 2>&1
  done
done
