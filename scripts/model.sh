#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

cmd="${1:-help}"
shift || true

case "$cmd" in
  chat)
    exec ./scripts/chat.sh "$@"
    ;;
  finetune|fine-tune|train)
    exec ./scripts/finetune.sh "$@"
    ;;
  check|test|eval)
    exec ./scripts/check.sh "$@"
    ;;
  ask|generate)
    exec .venv/bin/graile generate "$@"
    ;;
  activate)
    exec .venv/bin/graile model activate "$@"
    ;;
  models|list)
    exec .venv/bin/graile model list "$@"
    ;;
  status)
    echo "Active model:"
    python3 - <<'PY'
from pathlib import Path
import json
found = False
for p in sorted(Path('checkpoints').rglob('active.json')):
    j = json.loads(p.read_text())
    ck = j.get('path') or j.get('checkpoint')
    run = p.parent.name
    print(f"  {run} -> {ck}")
    found = True
if not found:
    print("  (none)")
PY
    echo
    echo "Runs:"
    ls -1 checkpoints/ 2>/dev/null || echo "  (none)"
    ;;
  help|-h|--help)
    cat <<'EOF'
Usage: ./scripts/model.sh <command> [args]

Commands:
  chat                         Chat with the active model
  finetune DATA [NAME] [STEPS] Fine-tune the active model on a JSONL file
  check [RUN]                  Run fixed intelligence probes (saves history)
  ask --prompt "..."           One-shot generation
  activate --checkpoint PATH   Set the default model
  models                       List model runs/checkpoints
  status                       Show active model and runs

Examples:
  ./scripts/model.sh chat
  ./scripts/model.sh finetune datasets/processed/chat-sft-v1.jsonl graile-0.5 200
  ./scripts/model.sh check graile-0.4
  ./scripts/model.sh ask --checkpoint checkpoints/graile-0.4/model.pt --prompt "User: hi\nAssistant:"
EOF
    ;;
  *)
    echo "Unknown command: $cmd" >&2
    ./scripts/model.sh help >&2
    exit 2
    ;;
esac
