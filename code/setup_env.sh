#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ "$(uname -s)" != Linux ]]; then echo 'Run this script in a Linux terminal.' >&2; exit 1; fi
CONDA_BIN="${CONDA_BIN:-$(command -v conda || true)}"
ENV_PREFIX="${ENV_PREFIX:-$PWD/tools/neuro_cnn_py311}"
if [[ ! -x "$CONDA_BIN" ]]; then echo "Conda not found: $CONDA_BIN; set CONDA_BIN to its actual path." >&2; exit 1; fi
if [[ -e "$ENV_PREFIX" && ! -f "$ENV_PREFIX/.cnn_brain_owned" ]]; then
  echo "Refusing to modify an unrelated existing environment: $ENV_PREFIX" >&2; exit 1
fi
if [[ ! -d "$ENV_PREFIX" ]]; then
  "$CONDA_BIN" create -y -p "$ENV_PREFIX" python=3.11 pip
  touch "$ENV_PREFIX/.cnn_brain_owned"
fi
"$ENV_PREFIX/bin/python" -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu118
"$ENV_PREFIX/bin/python" -m pip install -r requirements.txt
mkdir -p logs
"$ENV_PREFIX/bin/python" -m pip freeze > logs/pip_freeze.txt
"$ENV_PREFIX/bin/python" run.py check-env
echo "Environment ready: $ENV_PREFIX/bin/python"
