#!/usr/bin/env bash
# Start a training run under PM2 so it survives a closed terminal.
#
#   ./start.sh smoke                      # uses configs/smoke.yaml, dataset "smoke"
#   ./start.sh mini CONFIG=configs/mini.yaml DATASET=tinystories-valid
#
# Use ./stop.sh <name> to stop it. For interactive runs, prefer
# `graile train pretrain ...` directly: Ctrl-C there checkpoints and exits.
set -euo pipefail

cd "$(dirname "$0")"

NAME="${1:-graile-train}"
shift || true

for pair in "$@"; do
  export "${pair?}"
done

if ! command -v pm2 >/dev/null 2>&1; then
  echo "pm2 is not installed. Install it with: npm install -g pm2" >&2
  exit 1
fi

if [[ ! -x .venv/bin/graile ]]; then
  echo "Graile is not installed. Run ./install.sh first." >&2
  exit 1
fi

export GRAILE_APP_NAME="${NAME}"
echo "starting ${NAME} under PM2 (logs in logs/pm2-*.log)"
pm2 start ecosystem.config.js --only "${NAME}" --update-env
pm2 status || true
