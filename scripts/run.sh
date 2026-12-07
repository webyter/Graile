#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if [ "${GRAILE_SKIP_BOOTSTRAP:-0}" != "1" ]; then
  ./scripts/bootstrap.sh
fi

export GRAILE_MODELS_DIR="${GRAILE_MODELS_DIR:-$PWD/.tools/models}"
export GRAILE_ALLOW_WEB="${GRAILE_ALLOW_WEB:-1}"
export GRAILE_DATA_DIR="${GRAILE_DATA_DIR:-$PWD/.tools/data}"
exec .venv/bin/uvicorn server.main:app --host 127.0.0.1 --port "${PORT:-12000}"
