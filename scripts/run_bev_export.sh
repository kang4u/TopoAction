#!/usr/bin/env bash
# D29: Phase-7 policy inputs (official TransFuser BEV + status) for test (official tokens), val, train.
set -euo pipefail
cd "$(dirname "$0")/.."
for sp in test val train; do
  nice -n 15 ${PYTHON:-python} scripts/export_bev.py --split "$sp" --workers 5 > "outputs/logs/bev_export_${sp}.log" 2>&1
done
