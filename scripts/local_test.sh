#!/usr/bin/env bash
# Run the test suite locally, exactly as CI does.
set -euo pipefail

cd "$(dirname "$0")/.."

if [[ -f .venv/bin/activate ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

export GRAILE_HOME="${GRAILE_HOME:-$(pwd)/.graile-test-home}"
export GRAILE_LOG_LEVEL="${GRAILE_LOG_LEVEL:-warning}"
mkdir -p "${GRAILE_HOME}"

echo "== ruff =="
ruff check graile tests

echo "== pytest =="
pytest -q --durations=10 "$@"

echo
echo "All checks passed. Artefacts under ${GRAILE_HOME}"
