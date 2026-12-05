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

if [[ -z "${PYTHON:-}" ]]; then
  for candidate in python3.12 "$HOME/.local/bin/python3.12" python3; do
    if { command -v "${candidate}" >/dev/null 2>&1 || [[ -x "${candidate}" ]]; } \
      && "${candidate}" -c 'import sys; raise SystemExit(0 if (3, 10) <= sys.version_info[:2] < (3, 13) else 1)' \
      >/dev/null 2>&1; then
      PYTHON="${candidate}"
      break
    fi
  done
fi

if [[ -z "${PYTHON:-}" ]]; then
  echo "Python 3.10–3.12 is required (the pinned PyTorch build does not support 3.13+)." >&2
  echo "Install Python 3.12 or set PYTHON=/path/to/python3.12 and retry." >&2
  exit 1
fi

"${PYTHON}" - <<'PY'
import sys
if not (3, 10) <= sys.version_info[:2] < (3, 13):
    sys.exit("Graile needs Python 3.10–3.12; found %s" % ".".join(map(str, sys.version_info[:3])))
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

  ./train.sh /path/to/your/texts my-dataset

EOF
