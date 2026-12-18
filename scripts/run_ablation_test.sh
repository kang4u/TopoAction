#!/usr/bin/env bash
# D23/D24 test runs (after the main D22 protocol). Skips finished tags.
#  union certificate (cost only): seeds x depth 1-4 x k {1,2,4,8,16}, D21 sbrq hyper-parameters
#  proxy / kappa variants: seeds x depth 1-4 x k {4,16}, hyper-parameters from locked_ablation_hparams.json
#  certificate coverage on greedy reconstructions (3 seeds)
set -euo pipefail
cd "$(dirname "$0")/.."
LOCK=outputs/metrics/locked_g3_hparams.json; ALOCK=outputs/metrics/locked_ablation_hparams.json
[ -f "$ALOCK" ] || { echo "missing $ALOCK"; exit 1; }
hp() { ${PYTHON:-python} -c "import json;d=json.load(open('$1'));print(d['$2']['$3'])"; }
BD=data/processed/bundle_test_all.pkl
run() {  # tag depth k lam_b sigma extra...
  local tag=$1 d=$2 k=$3 lb=$4 sg=$5; shift 5
  local b=$(( k < 8 ? k : 8 ))
  [ -f "outputs/metrics/g3_${tag}_summary.json" ] && return 0
  ${PYTHON:-python} experiments/run_sbrq_comparison.py --ckpt "$CK" --bundle $BD --depth "$d" --beam $b --k-eval "$k" \
    --lam-b "$lb" --sigma "$sg" --methods sbrq --batch 64 --tag "$tag" "$@" > "outputs/logs/g3_${tag}.log" 2>&1
}
for s in 42 123 2026; do
  CK=checkpoints/rvq_K256_L4_s${s}/best.pt
  for d in 1 2 3 4; do
    for k in 1 2 4 8 16; do
      run "test_s${s}_d${d}_k${k}_sbrqU" "$d" "$k" "$(hp $LOCK sbrq lam_b)" "$(hp $LOCK sbrq sigma)" --cert union
    done
    for v in iso t1 t2 k25 k50; do
      read -r -a extra <<< "$(hp $ALOCK $v extra)"
      for k in 4 16; do
        run "abl_s${s}_d${d}_k${k}_${v}" "$d" "$k" "$(hp $ALOCK $v lam_b)" "$(hp $ALOCK $v sigma)" "${extra[@]}" --cert union
      done
    done
  done
done
[ -f outputs/metrics/cert_coverage_test.csv ] || ${PYTHON:-python} experiments/run_certificate_coverage.py --tag test \
  > outputs/logs/cert_coverage_test.log 2>&1
