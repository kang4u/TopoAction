#!/usr/bin/env bash
# D31: Phase-7 protocol. Needs the P-CSQ checkpoints, the full train/val bundles and the BEV export.
set -euo pipefail
cd "$(dirname "$0")/.."
lab() {  # ckpt name method depth
  [ -f "outputs/downstream/labels_$2_$3_d$4.npz" ] || ${PYTHON:-python} experiments/make_policy_labels.py --ckpt "$1" \
    --name "$2" --method "$3" --depth "$4" >> outputs/logs/policy_labels.log 2>&1
}
pol() {  # labels tok-ckpt seed tag
  [ -f "outputs/downstream/policy_$4.npz" ] || ${PYTHON:-python} train_policy.py --labels "$1" --tok-ckpt "$2" \
    --seed "$3" --tag "$4" > "outputs/logs/policy_$4.log" 2>&1
}
for s in 42 123 2026; do
  R=checkpoints/rvq_K256_L4_s${s}/best.pt; P=checkpoints/pcsq_full_s${s}/best.pt
  for d in 1 2; do
    lab "$R" "rvq_s${s}" greedy "$d"; lab "$R" "rvq_s${s}" sbrq_bnb "$d"; lab "$P" "pcsq_s${s}" sbrq_bnb "$d"
    pol "outputs/downstream/labels_rvq_s${s}_greedy_d${d}.npz" "$R" "$s" "rvq_greedy_d${d}_s${s}"
    pol "outputs/downstream/labels_rvq_s${s}_sbrq_bnb_d${d}.npz" "$R" "$s" "rvq_sbrq_d${d}_s${s}"
    pol "outputs/downstream/labels_pcsq_s${s}_sbrq_bnb_d${d}.npz" "$P" "$s" "pcsq_sbrq_d${d}_s${s}"
  done
done
for f in outputs/downstream/policy_*.npz; do
  [ -f "${f%.npz}.pdms.csv" ] || nice -n 10 ${PYTHON:-python} scripts/score_official.py --traj "$f" --workers 8 \
    >> outputs/logs/policy_score.log 2>&1
done
