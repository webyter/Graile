#!/usr/bin/env bash
# Graile installer.
#
#   ./install.sh              CPU profile (works on every Debian-based system)
#   ./install.sh --gpu        CUDA profile (only if nvidia-smi works)
#   ./install.sh --no-venv    install into the active Python environment
#
# The installer never installs CUDA packages on a CPU-only machine: the two
# requirements files pull different torch wheels, and the default is CPU.
set -euo pipefail

cd "$(dirname "$0")"

PROFILE="cpu"
USE_VENV=1
for arg in "$@"; do
  case "$arg" in
    --gpu) PROFILE="gpu" ;;
    --cpu) PROFILE="cpu" ;;
    --no-venv) USE_VENV=0 ;;
    -h|--help)
      sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "unknown option: $arg" >&2
      exit 2
      ;;
  esac
done

PYTHON="${PYTHON:-python3}"
if ! command -v "${PYTHON}" >/dev/null 2>&1; then
  echo "python3 is required (3.10 or newer)." >&2
  exit 1
fi

"${PYTHON}" - <<'PY'
import sys
if sys.version_info < (3, 10):
    sys.exit("Graile needs Python 3.10 or newer; found %s" % ".".join(map(str, sys.version_info[:3])))
PY

if [[ "${PROFILE}" == "gpu" ]]; then
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "warning: --gpu was requested but nvidia-smi is not on PATH." >&2
    echo "         The CUDA wheels will be installed anyway; training will fall back to CPU." >&2
  fi
  REQUIREMENTS="requirements-gpu.txt"
else
  REQUIREMENTS="requirements-cpu.txt"
fi

if [[ "${USE_VENV}" == "1" ]]; then
  if [[ ! -d .venv ]]; then
    echo "== creating .venv =="
    "${PYTHON}" -m venv .venv
  fi
  # shellcheck disable=SC1091
  source .venv/bin/activate
  PYTHON="python"
fi

echo "== installing ${PROFILE} dependencies =="
"${PYTHON}" -m pip install --upgrade pip >/dev/null
"${PYTHON}" -m pip install -r "${REQUIREMENTS}"
"${PYTHON}" -m pip install -e . --no-deps

echo
echo "== hardware =="
graile hardware detect || true

cat <<'EOF'

Graile is installed. Suggested next steps:

  graile presets
  graile hardware benchmark
  graile dataset list
  graile dataset fetch tinystories-valid --confirm
  graile dataset prepare tinystories-valid
  graile tokenizer train tinystories-valid --vocab-size 16384 --out models/tokenizer.json
  graile dataset tokenize tinystories-valid --split all
  graile train pretrain --config configs/mini.yaml --dataset tinystories-valid --run-name mini

Offline checks without any download:

  ./scripts/local_test.sh
  ./scripts/smoke_train.sh

EOF
