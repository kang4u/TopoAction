#!/usr/bin/env bash
# D30: official navtest token semantics.
set -euo pipefail
cd "$(dirname "$0")/.."
nice -n 15 ${PYTHON:-python} scripts/export_official_test.py --workers 5 > outputs/logs/export_official_test.log 2>&1
