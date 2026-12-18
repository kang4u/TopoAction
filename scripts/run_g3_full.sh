#!/usr/bin/env bash
# D25: full-label methods. (1) val diagnosis of the depth effect, (2) D20 grid for sbrq_cps on val, (3) test protocol.
#  sbrq_bnb  (cert union; ablation none/lipschitz/lifted; beam 8): seeds x depth 1-4            em_full (beam 8): seeds x depth 1-2, seed 42 x depth 3-4
#  sbrq_cps  (cert union, beam min(8,k)): seeds x depth 1-4 x k {1,2,4,8,16}
set -euo pipefail
cd "$(dirname "$0")/.."
VB=data/processed/bundle_val_4000.pkl; BD=data/processed/bundle_test_all.pkl
CK=checkpoints/rvq_K256_L4_s42/best.pt
for d in 2 3 4; do
  tag="val_diag_d${d}"
  [ -f "outputs/metrics/g3_${tag}_summary.json" ] || ${PYTHON:-python} experiments/run_sbrq_comparison.py --ckpt $CK \
    --bundle $VB --depth $d --beam 8 --k-eval 16 --lam-b 0.01 --sigma 0.1 --cert union \
    --methods greedy,sem_beam,sbrq,em_full,sbrq_bnb --tag $tag > outputs/logs/g3_${tag}.log 2>&1
done
for lb in 0.01 0.05 0.2; do
  for sg in 0.05 0.1 0.3; do
    tag="tune_cps_lb${lb}_sg${sg}"
    [ -f "outputs/metrics/g3_${tag}_summary.json" ] || ${PYTHON:-python} experiments/run_sbrq_comparison.py --ckpt $CK \
      --bundle $VB --depth 2 --beam 4 --k-eval 4 --lam-b $lb --sigma $sg --cert union --methods sbrq_cps --tag $tag \
      > outputs/logs/g3_${tag}.log 2>&1
  done
done
${PYTHON:-python} - <<'PY'
import json, glob
best = None
for p in glob.glob("outputs/metrics/g3_tune_cps_*_summary.json"):
    s = json.load(open(p)); r = s["methods"]["sbrq_cps"]
    key = (round(r["j_srd"], 10), r["exact_per_sample"])
    if best is None or key < best[0]:
        best = (key, {"lam_b": s["args"]["lam_b"], "sigma": s["args"]["sigma"], "val_j_srd": r["j_srd"]})
lock = json.load(open("outputs/metrics/locked_g3_hparams.json"))
lock["sbrq_cps"] = best[1]
json.dump(lock, open("outputs/metrics/locked_g3_hparams.json", "w"), indent=2)
print("locked sbrq_cps", best[1])
PY
hp() { ${PYTHON:-python} -c "import json;d=json.load(open('outputs/metrics/locked_g3_hparams.json'));print(d['$1']['$2'])"; }
run() {  # tag method depth beam k lam_b sigma [cert]
  [ -f "outputs/metrics/g3_$1_summary.json" ] && return 0
  ${PYTHON:-python} experiments/run_sbrq_comparison.py --ckpt "$CK" --bundle $BD --methods "$2" --depth "$3" --beam "$4" \
    --k-eval "$5" --lam-b "$6" --sigma "$7" --cert "${8:-union}" --batch 64 --tag "$1" > "outputs/logs/g3_$1.log" 2>&1
}
for s in 42 123 2026; do
  CK=checkpoints/rvq_K256_L4_s${s}/best.pt
  for d in 1 2 3 4; do
    run "test_s${s}_d${d}_bnb" sbrq_bnb "$d" 8 16 0 0.1
    for c in none lipschitz lifted; do run "test_s${s}_d${d}_bnb${c}" sbrq_bnb "$d" 8 16 0 0.1 "$c"; done
    for k in 1 2 4 8 16; do
      run "test_s${s}_d${d}_k${k}_cps" sbrq_cps "$d" $(( k < 8 ? k : 8 )) "$k" "$(hp sbrq_cps lam_b)" "$(hp sbrq_cps sigma)"
    done
  done
done
for s in 42 123 2026; do
  CK=checkpoints/rvq_K256_L4_s${s}/best.pt
  for d in 1 2; do run "test_s${s}_d${d}_emfull" em_full "$d" 8 16 0 0.1; done
done
CK=checkpoints/rvq_K256_L4_s42/best.pt
for d in 3 4; do run "test_s42_d${d}_emfull" em_full "$d" 8 16 0 0.1; done
