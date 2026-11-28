#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
MODE="${1:-pilot}"
if [[ "$MODE" != pilot && "$MODE" != formal ]]; then echo 'Usage: bash run_pipeline.sh pilot|formal' >&2; exit 1; fi
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo 'Set CUDA_VISIBLE_DEVICES to one permitted GPU after checking nvidia-smi; no automatic GPU selection.' >&2; exit 1
fi
mkdir -p logs
LOG="logs/${MODE}_$(date -u +%Y%m%dT%H%M%SZ).log"
{
  bash server.sh check-env
  bash server.sh inspect
  bash server.sh prepare
  bash server.sh features --device cuda:0 --batch-size "${BATCH_SIZE:-64}"
  bash server.sh reliability
  bash server.sh run --config "configs/$MODE.json" --out "results/$MODE"
  bash server.sh plot --out "results/$MODE"
} 2>&1 | tee "$LOG"
