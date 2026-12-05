#!/usr/bin/env bash
# End-to-end smoke run on the bundled corpus: tokenizer -> dataset -> training
# -> generation. Takes a few minutes on a laptop CPU and proves the pipeline.
set -euo pipefail

cd "$(dirname "$0")/.."

if [[ -f .venv/bin/activate ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

STEPS="${STEPS:-120}"
VENV_BIN="graile"

echo "== hardware =="
"${VENV_BIN}" hardware detect

echo
echo "== tokenizer (vocab target 2400) =="
"${VENV_BIN}" tokenizer train tests/fixtures/seed_corpus.txt \
  --vocab-size 2400 --out models/smoke/tokenizer.json --max-bytes 2000000 | tail -n 1

SMOKE_CONFIG="$(mktemp)"
trap 'rm -f "$SMOKE_CONFIG"' EXIT
VOCAB_SIZE="$(python - "$SMOKE_CONFIG" "$STEPS" <<'PY'
import sys
from pathlib import Path

import yaml

from graile.tokenizer.vocab import Tokenizer

vocab_size = Tokenizer.load("models/smoke/tokenizer.json").vocab_size
config = yaml.safe_load(Path("configs/smoke.yaml").read_text(encoding="utf-8"))
config["model"]["vocab_size"] = vocab_size
config["tokenizer"]["vocab_size"] = vocab_size
config["train"]["max_steps"] = int(sys.argv[2])
config["train"]["warmup_steps"] = min(
    config["train"]["warmup_steps"], max(1, int(sys.argv[2]) // 10)
)
Path(sys.argv[1]).write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
print(vocab_size)
PY
)"

echo
echo "== dataset =="
mkdir -p datasets/raw/smoke
cp tests/fixtures/seed_corpus.txt datasets/raw/smoke/corpus.txt
"${VENV_BIN}" dataset prepare smoke --train-ratio 0.8
"${VENV_BIN}" dataset tokenize smoke --split all

echo
echo "== model (vocab ${VOCAB_SIZE}) =="
"${VENV_BIN}" model create --name smoke --preset low --vocab-size "${VOCAB_SIZE}" \
  --layers 3 --d-model 96 --heads 4 --kv-heads 2 --d-ff 256 --context 128

echo
echo "== training (${STEPS} steps) =="
"${VENV_BIN}" train pretrain --config "${SMOKE_CONFIG}" --dataset smoke \
  --run-name smoke --steps "${STEPS}" --device cpu

echo
echo "== generation =="
"${VENV_BIN}" generate --run smoke --prompt "The river" --max-tokens 32 --greedy

echo
echo "Smoke run finished. Inspect checkpoints/ for the run directory."
