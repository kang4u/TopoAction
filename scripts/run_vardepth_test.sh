#!/usr/bin/env bash
# D35: adaptive-depth (variable-rate) validation + test sweep.
# 1) equality check on 2000 val samples: sbrq_bnb == em_full (codes and depth per sample) at lam_r in {0, 1e-3};
# 2) test sweep, seed 42 x 8 lam_r, seeds 123/2026 x 3 lam_r.
set -euo pipefail
cd "$(dirname "$0")/.."
CK=checkpoints/rvq_K256_L4_s42/best.pt
run() {  # bundle lam tag
  local tag="$3"
  [ -f "outputs/metrics/g3_${tag}_summary.json" ] && return 0
  ${PYTHON:-python} experiments/run_sbrq_comparison.py --ckpt "$CK" --bundle "$1" --depth 4 --beam 8 --k-eval 16 \
    --lam-s 1.0 --lam-b 0.01 --lam-r "$2" --sigma 0.1 --cert union --methods "$4" --variable-depth --save-codes \
    --batch 64 --limit "$5" --tag "$tag" > "outputs/logs/g3_${tag}.log" 2>&1
}
VB=data/processed/bundle_val_4000.pkl
for lr in 0 1e-3; do
  for m in em_full sbrq_bnb; do run $VB "$lr" "vdcheck_${m}_lr${lr}" "$m" 2000; done
done
${PYTHON:-python} - <<'PY'
import json, pandas as pd
out = {}
for lr in ("0", "1e-3"):
    a = pd.read_csv(f"outputs/metrics/g3_vdcheck_em_full_lr{lr}.csv").sort_values("i")
    b = pd.read_csv(f"outputs/metrics/g3_vdcheck_sbrq_bnb_lr{lr}.csv").sort_values("i")
    same_codes = (a.codes.fillna("") == b.codes.fillna("")).mean()
    same_depth = (a.depth == b.depth).mean()
    same_j = ((a.cmse - b.cmse).abs() < 1e-12).mean()
    out[f"lam_r_{lr}"] = {"n": len(a), "same_codes": float(same_codes), "same_depth": float(same_depth),
                          "same_cmse": float(same_j), "mean_bits": float(a.bits.mean()),
                          "depth_hist": a.depth.value_counts().sort_index().to_dict()}
json.dump(out, open("outputs/metrics/vardepth_equality.json", "w"), indent=1)
print(json.dumps(out, indent=1))
assert all(v["same_codes"] == 1.0 and v["same_depth"] == 1.0 for v in out.values()), "variable-depth equality failed"
PY
BD=data/processed/bundle_test_all.pkl
for lr in 0 2e-4 5e-4 1e-3 2e-3 5e-3 1e-2 2e-2; do run $BD "$lr" "vd_test_s42_lr${lr}" sbrq_bnb 0; done
for s in 123 2026; do for lr in 0 1e-3 1e-2; do run $BD "$lr" "vd_test_s${s}_lr${lr}" sbrq_bnb 0; done; done
