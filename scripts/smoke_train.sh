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
echo "== tokenizer (vocab 2400) =="
"${VENV_BIN}" tokenizer train tests/fixtures/seed_corpus.txt \
  --vocab-size 2400 --out models/smoke/tokenizer.json --max-bytes 2000000

echo
echo "== dataset =="
mkdir -p datasets/raw/smoke
cp tests/fixtures/seed_corpus.txt datasets/raw/smoke/corpus.txt
"${VENV_BIN}" dataset prepare smoke --min-quality 0.0 --min-chars 32
"${VENV_BIN}" dataset tokenize smoke --split all

echo
echo "== model =="
"${VENV_BIN}" model create --name smoke --preset mini-s --vocab-size 2400 \
  --layers 3 --d-model 96 --heads 4 --kv-heads 2 --d-ff 256 --context 128

echo
echo "== training (${STEPS} steps) =="
"${VENV_BIN}" train pretrain --config configs/smoke.yaml --dataset smoke \
  --run-name smoke --steps "${STEPS}" --device cpu

echo
echo "== generation =="
"${VENV_BIN}" generate --run smoke --prompt "The river" --max-tokens 32 --greedy

echo
echo "Smoke run finished. Inspect checkpoints/ for the run directory."
