#!/usr/bin/env bash
# D37: beam width B and maximum depth L sweep on validation (descriptive; paper setting B = 8 fixed in D20).
set -euo pipefail
cd "$(dirname "$0")/.."
VB=data/processed/bundle_val_4000.pkl
CK=checkpoints/rvq_K256_L4_s42/best.pt
run() {  # tag extra-args...
  local tag="$1"; shift
  [ -f "outputs/metrics/g3_${tag}_summary.json" ] && return 0
  ${PYTHON:-python} experiments/run_sbrq_comparison.py --ckpt "$CK" --bundle $VB --k-eval 16 --lam-s 1.0 --lam-b 0.01 \
    --sigma 0.1 --cert union --methods sbrq_bnb --batch 64 --tag "$tag" "$@" > "outputs/logs/g3_${tag}.log" 2>&1
}
for B in 1 2 4 8 16; do for d in 2 4; do run "hp_val_B${B}_d${d}" --beam $B --depth $d; done; done
for Lm in 1 2 3 4; do run "hp_val_L${Lm}_lr1e-3" --beam 8 --depth 4 --variable-depth --max-depth $Lm --lam-r 1e-3; done
