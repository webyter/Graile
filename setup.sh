#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  cat <<'EOF'
Usage: ./setup.sh [--cpu | --gpu] [--no-venv]

Install Python dependencies and build the dashboard when Node.js/npm are available.
EOF
  exit 0
fi

"${ROOT}/install.sh" "$@"

if command -v npm >/dev/null 2>&1; then
  echo
  echo "== building dashboard =="
  (cd "${ROOT}/frontend" && npm ci && npm run build)
else
  echo "warning: npm is missing; the API is installed but the dashboard was not built." >&2
  echo "         Install Node.js 20+ and npm, then run: cd frontend && npm ci && npm run build" >&2
fi

echo
echo "Setup complete. Train on your corpus with ./train.sh /path/to/texts."
