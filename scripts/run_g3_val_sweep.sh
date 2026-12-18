#!/usr/bin/env bash
# G3 development sweep on val (4000 samples): exact-evaluation budget k_eval x depth. Skips finished tags.
set -euo pipefail
cd "$(dirname "$0")/.."
CK=checkpoints/rvq_K256_L4_s42/best.pt
BD=data/processed/bundle_val_4000.pkl
for d in 1 2; do
  for k in 1 2 4 8 16; do
    b=$(( k < 8 ? k : 8 ))
    tag="val_d${d}_k${k}"
    [ -f "outputs/metrics/g3_${tag}_summary.json" ] && continue
    ${PYTHON:-python} experiments/run_sbrq_comparison.py --ckpt $CK --bundle $BD --depth $d --beam $b --k-eval $k \
      --methods greedy,geo_beam,sem_beam,sym_brq,sbrq --tag $tag > outputs/logs/g3_${tag}.log 2>&1
  done
  tag="val_d${d}_em"
  [ -f "outputs/metrics/g3_${tag}_summary.json" ] || ${PYTHON:-python} experiments/run_sbrq_comparison.py --ckpt $CK \
    --bundle $BD --depth $d --beam 8 --k-eval 16 --methods em_beam --tag $tag > outputs/logs/g3_${tag}.log 2>&1
done
