#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"

usage() {
  cat <<'EOF'
Usage:
  ./train.sh --offline CORPUS_PATH [RUN_NAME] [STEPS]
  ./train.sh --online SOURCE --confirm [RUN_NAME] [STEPS]
  ./train.sh CORPUS_PATH [RUN_NAME] [STEPS]

Examples:
  ./train.sh --offline ~/my-text-files my-model 1000
  ./train.sh --online tinystories-valid --confirm stories 1000

Offline mode reads a local file or directory without fetching a corpus.
Online mode downloads a named, checksum-verified source before training; --confirm
acknowledges its download and licence. Both modes train locally and need no
network connection once their data and dependencies are available.
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

MODE="offline"
SOURCE=""
if [[ "${1:-}" == "--online" ]]; then
  if [[ "$#" -lt 3 || "$#" -gt 5 || "${3:-}" != "--confirm" ]]; then
    usage >&2
    echo "Online mode requires --confirm after the source name." >&2
    exit 2
  fi
  MODE="online"
  SOURCE="$2"
  shift 3
elif [[ "${1:-}" == "--offline" ]]; then
  shift
fi

if [[ "${MODE}" == "offline" && ( "$#" -lt 1 || "$#" -gt 3 ) ]]; then
  usage >&2
  exit 2
fi
if [[ "${MODE}" == "online" && "$#" -gt 2 ]]; then
  usage >&2
  exit 2
fi

if [[ "${MODE}" == "offline" ]]; then
  CORPUS="${1}"
  if [[ ! -e "${CORPUS}" ]]; then
    echo "Corpus path does not exist: ${CORPUS}" >&2
    exit 2
  fi
  CORPUS="$(cd "$(dirname "${CORPUS}")" && pwd)/$(basename "${CORPUS}")"
  RUN_NAME="${2:-dataset-$(date -u +%Y%m%d-%H%M%S)}"
  STEPS="${3:-1000}"
else
  CORPUS="${ROOT}/datasets/raw/${SOURCE}"
  RUN_NAME="${1:-${SOURCE}-$(date -u +%Y%m%d-%H%M%S)}"
  STEPS="${2:-1000}"
fi

if [[ ! "${RUN_NAME}" =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,47}$ ]]; then
  echo "Run name must start with a letter or digit and contain only letters, digits, _ or -." >&2
  exit 2
fi
if [[ ! "${STEPS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "Steps must be a positive integer." >&2
  exit 2
fi

GRAILE="${ROOT}/.venv/bin/graile"
if [[ ! -x "${GRAILE}" ]]; then
  echo "Graile is not installed; running setup first."
  "${ROOT}/setup.sh"
fi

PYTHON="${ROOT}/.venv/bin/python"

if [[ -e "${ROOT}/datasets/processed/${RUN_NAME}" \
  || -e "${ROOT}/datasets/tokenized/${RUN_NAME}.train.bin" \
  || -e "${ROOT}/models/${RUN_NAME}" ]]; then
  echo "Run name '${RUN_NAME}' already has dataset or model files; choose another name." >&2
  exit 2
fi

if [[ "${MODE}" == "online" ]]; then
  echo "== downloading approved source: ${SOURCE} =="
  "${GRAILE}" dataset fetch "${SOURCE}" --confirm
fi

TOKENIZER="${ROOT}/models/${RUN_NAME}/tokenizer.json"
CONFIG="${ROOT}/models/${RUN_NAME}/train.yaml"
mkdir -p "$(dirname "${TOKENIZER}")"

echo "== preparing dataset: ${RUN_NAME} =="
"${GRAILE}" dataset prepare "${RUN_NAME}" --input "${CORPUS}" --train-ratio 0.8

echo
echo "== training tokenizer =="
"${GRAILE}" tokenizer train "${RUN_NAME}" --vocab-size 16384 --out "${TOKENIZER}" | tail -n 1
"${GRAILE}" dataset tokenize "${RUN_NAME}" --tokenizer "${TOKENIZER}" --split all

echo
echo "== creating model config =="
"${PYTHON}" "${ROOT}/scripts/create_train_config.py" \
  --tokenizer "${TOKENIZER}" \
  --run-name "${RUN_NAME}" \
  --steps "${STEPS}" \
  --output "${CONFIG}"

echo
echo "== training =="
"${GRAILE}" train pretrain \
  --config "${CONFIG}" \
  --dataset "${RUN_NAME}" \
  --tokenizer "${TOKENIZER}" \
  --run-name "${RUN_NAME}"

echo
echo "Run complete. Status: ${GRAILE} train status --run ${RUN_NAME}"
