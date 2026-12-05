#!/usr/bin/env bash
# Score a run on the fixed probes and append the result to the history.
#
# Usage:
#   scripts/intelligence_check.sh RUN_NAME [extra `graile tasks` options]
#
# The probes are fixed, so the overall percentage is comparable between runs.
# History is append-only at datasets/evaluation/intelligence-history.jsonl.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [[ $# -lt 1 || -z "${1:-}" ]]; then
  echo "usage: scripts/intelligence_check.sh RUN_NAME [options]" >&2
  exit 2
fi

RUN="$1"
shift

exec .venv/bin/graile tasks --run "$RUN" --history --compare --out "datasets/evaluation/${RUN}-tasks.json" "$@"
