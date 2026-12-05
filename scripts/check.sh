#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
RUN="${1:-}"
shift || true
if [[ -n "$RUN" ]]; then
  exec .venv/bin/graile tasks --run "$RUN" --history --compare "$@"
fi
exec .venv/bin/graile tasks --history --compare "$@"
