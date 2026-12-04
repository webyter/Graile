#!/usr/bin/env bash
# Stop a PM2-managed run gracefully: ask the trainer to checkpoint first, then
# stop the process. The checkpoint is written at the next step boundary.
#
#   ./stop.sh smoke
set -euo pipefail

cd "$(dirname "$0")"

NAME="${1:-graile-train}"

if command -v graile >/dev/null 2>&1; then
  echo "asking the trainer for a clean stop..."
  graile train stop --run "${NAME}" || true
  sleep 5
fi

if ! command -v pm2 >/dev/null 2>&1; then
  echo "pm2 is not installed; nothing to stop." >&2
  exit 0
fi

pm2 stop "${NAME}" || true
pm2 delete "${NAME}" || true
pm2 status || true
