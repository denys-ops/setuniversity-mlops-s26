#!/bin/sh
# HW4 bonus — one-shot: build the reference (if missing) then generate the drift report.
set -e

if [ ! -f "${REF_PATH:-/data/reference.parquet}" ]; then
  echo "→ reference not found, building it from the HW1 labelled set..."
  python build_reference.py
fi

echo "→ generating drift report..."
python drift_report.py
