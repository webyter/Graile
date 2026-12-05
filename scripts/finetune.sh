#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

usage() {
  cat <<'EOF'
Usage:
  ./scripts/finetune.sh DATA.jsonl [RUN_NAME] [STEPS]

Examples:
  ./scripts/finetune.sh datasets/processed/chat-sft-v1.jsonl my-model 200
  ./scripts/finetune.sh mydata.jsonl

Fine-tunes the active Graile model on a chat/instruction JSONL file.
The result is saved as a new checkpoint run (the original is kept).
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" || $# -lt 1 ]]; then
  usage
  exit $([[ $# -lt 1 ]] && echo 2 || echo 0)
fi

DATA="$1"
RUN_NAME="${2:-finetune-$(date +%Y%m%d-%H%M%S)}"
STEPS="${3:-200}"
CONFIG="${CONFIG:-configs/chat-sft.yaml}"

# Use the active checkpoint if present, otherwise fall back to the best known one.
CHECKPOINT="${CHECKPOINT:-}"
if [[ -z "$CHECKPOINT" ]]; then
  CHECKPOINT=$(python3 - <<'PY'
from pathlib import Path
import json
# prefer active.json
for active in Path('checkpoints').rglob('active.json'):
    try:
        j = json.loads(active.read_text())
        p = j.get('checkpoint') or j.get('path')
        if p and Path(p).exists():
            print(p); raise SystemExit
    except SystemExit:
        raise
    except Exception:
        pass
# fall back to best.json
for best in sorted(Path('checkpoints').rglob('best.json')):
    try:
        run = best.parent
        j = json.loads(best.read_text())
        name = j.get('checkpoint')
        if name:
            p = run / f"{name}.pt"
            if p.exists():
                print(p); raise SystemExit
    except SystemExit:
        raise
    except Exception:
        pass
PY
)
fi

if [[ -z "$CHECKPOINT" || ! -f "$CHECKPOINT" ]]; then
  echo "No checkpoint found. Pass CHECKPOINT=/path/to/checkpoint.pt" >&2
  exit 1
fi

echo "Fine-tuning: $CHECKPOINT"
echo "Data:        $DATA"
echo "Run name:    $RUN_NAME"
echo "Steps:       $STEPS"
echo

exec .venv/bin/graile train instruct \
  --config "$CONFIG" \
  --data "$DATA" \
  --checkpoint "$CHECKPOINT" \
  --run-name "$RUN_NAME" \
  --steps "$STEPS"
