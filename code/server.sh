#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-$PWD/tools/neuro_cnn_py311/bin/python}"
export OMP_NUM_THREADS="${CPU_THREADS:-8}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export NUMEXPR_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONUNBUFFERED=1
mkdir -p logs
exec "$PY" -u run.py "$@"
