#!/usr/bin/env bash
# D28: P-CSQ Stage-2 protocol. Needs the train/val mirror pairs (scripts/run_cf_mining.sh); tunes on val (seed 42), trains 3 seeds of the
# selected configuration + controls/ablations, then evaluates on test (natural samples and counterfactual pairs).
set -euo pipefail
cd "$(dirname "$0")/.."
if ! { [ -f data/processed/cf_pairs_train.pkl ] && [ -f data/processed/cf_pairs_val.pkl ]; }; then
  echo "missing inputs: run the previous pipeline step first (docs/REPRODUCE.md)" >&2; exit 1
fi
tr() {  # tag seed extra...
  local tag=$1 s=$2; shift 2
  [ -f "checkpoints/pcsq_${tag}_s${s}/metrics.csv" ] || ${PYTHON:-python} train_pcsq.py --seed "$s" --tag "$tag" "$@" \
    > "outputs/logs/pcsq_${tag}_s${s}.log" 2>&1
}
# (1) val grid (seed 42): lam_a x temp, lam_b = 0.01
for a in 0.03 0.1 0.3; do for T in 0.01 0.03; do tr "g_a${a}_T${T}" 42 --lam-a $a --temp $T --lam-b 0.01; done; done
${PYTHON:-python} - <<'PY'
import json, glob, pandas as pd
best = None
for p in glob.glob("checkpoints/pcsq_g_*_s42/metrics.csv"):
    m = pd.read_csv(p); j = m.j_val.dropna().min()
    cfg = json.load(open(p.replace("metrics.csv", "config.json")))
    if best is None or j < best[0]:
        best = (j, {"lam_a": cfg["lam_a"], "temp": cfg["temp"], "lam_b": cfg["lam_b"], "val_j": float(j)})
json.dump(best[1], open("outputs/metrics/locked_pcsq.json", "w"), indent=2)
print("locked", best[1])
PY
A=$(${PYTHON:-python} -c "import json;print(json.load(open('outputs/metrics/locked_pcsq.json'))['lam_a'])")
T=$(${PYTHON:-python} -c "import json;print(json.load(open('outputs/metrics/locked_pcsq.json'))['temp'])")
# (2) 3 seeds: full (P-CSQ + SB), P-CSQ only (lam_b 0), SB only (lam_a 0), continued-training control
for s in 42 123 2026; do
  tr full "$s" --lam-a "$A" --temp "$T" --lam-b 0.01
  tr pcsqonly "$s" --lam-a "$A" --temp "$T" --lam-b 0
  tr sbonly "$s" --lam-a 0 --temp "$T" --lam-b 0.01
  tr control "$s" --control
done
# (3) test evaluation: natural samples (greedy, sbrq_bnb) and counterfactual pairs
BD=data/processed/bundle_test_all.pkl
for v in full pcsqonly sbonly control; do
  for s in 42 123 2026; do
    CK=checkpoints/pcsq_${v}_s${s}/best.pt
    for d in 1 2 3 4; do
      tag="test_pcsq_${v}_s${s}_d${d}"
      [ -f "outputs/metrics/g3_${tag}_summary.json" ] || ${PYTHON:-python} experiments/run_sbrq_comparison.py --ckpt "$CK" \
        --bundle $BD --depth "$d" --beam 8 --k-eval 16 --lam-b 0 --sigma 0.1 --cert union --methods greedy,sbrq_bnb \
        --batch 64 --tag "$tag" > "outputs/logs/g3_${tag}.log" 2>&1
    done
    [ -f "outputs/metrics/pairs_test_pcsq_${v}_s${s}.csv" ] || ${PYTHON:-python} experiments/eval_pairs.py --ckpt "$CK" \
      --split test --tag "pcsq_${v}_s${s}" > "outputs/logs/pairs_pcsq_${v}_s${s}.log" 2>&1
  done
done
for s in 42 123 2026; do
  CK=checkpoints/rvq_K256_L4_s${s}/best.pt
  [ -f "outputs/metrics/pairs_test_rvq_s${s}.csv" ] || ${PYTHON:-python} experiments/eval_pairs.py --ckpt "$CK" \
    --split test --tag "rvq_s${s}" > "outputs/logs/pairs_rvq_s${s}.log" 2>&1
done
