#!/usr/bin/env bash
# Phase-7 labels need the semantics of every train/val sample (SBRQ encoding of the expert trajectories).
set -euo pipefail
cd "$(dirname "$0")/.."
for sp in val train; do
  [ -f "data/processed/bundle_${sp}_all.pkl" ] || nice -n 15 ${PYTHON:-python} scripts/build_bundle.py --split "$sp" \
    --workers 6 > "outputs/logs/bundle_${sp}_all.log" 2>&1
done
