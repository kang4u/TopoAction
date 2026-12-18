#!/usr/bin/env bash
# G3 test protocol (D22). Requires outputs/metrics/locked_g3_hparams.json (D21). Skips finished tags.
#  cheap methods: seeds {42,123,2026} x depth {1..4} x k_eval {1,2,4,8,16}
#  em_beam:       seeds {42,123,2026} x depth {1,2};  seed 42 x depth {3,4}
set -euo pipefail
cd "$(dirname "$0")/.."
LOCK=outputs/metrics/locked_g3_hparams.json
[ -f "$LOCK" ] || { echo "missing $LOCK"; exit 1; }
hp() { ${PYTHON:-python} -c "import json;d=json.load(open('$LOCK'));print(d['$1']['$2'])"; }
BD=data/processed/bundle_test_all.pkl
run() {  # tag methods depth k lam_b sigma
  local tag=$1 meth=$2 d=$3 k=$4 lb=$5 sg=$6 b
  b=$(( k < 8 ? k : 8 ))
  [ -f "outputs/metrics/g3_${tag}_summary.json" ] && return 0
  ${PYTHON:-python} experiments/run_sbrq_comparison.py --ckpt "$CK" --bundle $BD --depth "$d" --beam $b --k-eval "$k" \
    --lam-b "$lb" --sigma "$sg" --methods "$meth" --batch 64 --tag "$tag" > "outputs/logs/g3_${tag}.log" 2>&1
}
for s in 42 123 2026; do
  CK=checkpoints/rvq_K256_L4_s${s}/best.pt
  for d in 1 2 3 4; do
    run "test_s${s}_d${d}_base" greedy,geo_beam "$d" 16 0 0.1
    for k in 1 2 4 8 16; do
      run "test_s${s}_d${d}_k${k}_sem" sem_beam "$d" "$k" 0 0.1
      run "test_s${s}_d${d}_k${k}_sym" sym_brq "$d" "$k" "$(hp sym_brq lam_b)" "$(hp sym_brq sigma)"
      run "test_s${s}_d${d}_k${k}_sbrq" sbrq "$d" "$k" "$(hp sbrq lam_b)" "$(hp sbrq sigma)"
    done
  done
done
for s in 42 123 2026; do
  CK=checkpoints/rvq_K256_L4_s${s}/best.pt
  for d in 1 2; do run "test_s${s}_d${d}_em" em_beam "$d" 8 "$(hp em_beam lam_b)" "$(hp em_beam sigma)"; done
done
CK=checkpoints/rvq_K256_L4_s42/best.pt
for d in 3 4; do run "test_s42_d${d}_em" em_beam "$d" 8 "$(hp em_beam lam_b)" "$(hp em_beam sigma)"; done
