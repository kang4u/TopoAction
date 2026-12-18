#!/usr/bin/env bash
# D23 boundary-metric ablation: D20 grid on val for each proxy variant (inside SBRQ, lifted certificate). Skips finished tags.
set -euo pipefail
cd "$(dirname "$0")/.."
CK=checkpoints/rvq_K256_L4_s42/best.pt
BD=data/processed/bundle_val_4000.pkl
for v in iso t1 t2 k25 k50; do
  case $v in
    iso) extra="--proxy isotropic" ;; t1) extra="--proxy taylor1" ;; t2) extra="--proxy taylor2" ;;
    k25) extra="--kappa 0.25" ;; k50) extra="--kappa 0.5" ;;
  esac
  for lb in 0.01 0.05 0.2; do
    for sg in 0.05 0.1 0.3; do
      tag="tune_abl_${v}_lb${lb}_sg${sg}"
      [ -f "outputs/metrics/g3_${tag}_summary.json" ] || ${PYTHON:-python} experiments/run_sbrq_comparison.py --ckpt $CK \
        --bundle $BD --depth 2 --beam 4 --k-eval 4 --lam-b $lb --sigma $sg --methods sbrq $extra --tag $tag \
        > outputs/logs/g3_${tag}.log 2>&1
    done
  done
done
${PYTHON:-python} scripts/select_hparams.py
