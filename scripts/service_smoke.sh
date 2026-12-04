#!/usr/bin/env bash
# Start the local service on a loopback port, hit the read endpoints, stop it.
#
# This is the only check that goes through a real socket: pytest uses
# FastAPI's TestClient, which never binds a port. It runs with --no-auth so it
# needs no password, and it only reads, so it cannot change your database.
set -euo pipefail

cd "$(dirname "$0")/.."

GRAILE_BIN="${GRAILE_BIN:-}"
if [[ -z "${GRAILE_BIN}" ]]; then
  if [[ -x .venv/bin/graile ]]; then
    GRAILE_BIN=".venv/bin/graile"
  else
    GRAILE_BIN="$(command -v graile || true)"
  fi
fi
if [[ -z "${GRAILE_BIN}" ]]; then
  echo "no graile executable found; run ./install.sh first" >&2
  exit 1
fi

PYTHON_BIN="${PYTHON_BIN:-python3}"
PORT="${PORT:-8799}"
LOG="logs/service-smoke.log"
mkdir -p logs

"${GRAILE_BIN}" serve --no-auth --port "${PORT}" >"${LOG}" 2>&1 &
SERVER=$!
cleanup() {
  kill "${SERVER}" 2>/dev/null || true
  wait "${SERVER}" 2>/dev/null || true
}
trap cleanup EXIT

"${PYTHON_BIN}" - "${PORT}" <<'PY'
import json
import sys
import time
import urllib.error
import urllib.request

port = int(sys.argv[1])
base = f"http://127.0.0.1:{port}"

for _ in range(80):
    try:
        with urllib.request.urlopen(base + "/api/health", timeout=2) as response:
            health = json.load(response)
        break
    except (urllib.error.URLError, OSError, ValueError):
        time.sleep(0.25)
else:
    raise SystemExit("the service did not answer /api/health")

assert health["status"] == "ok", health
for path in (
    "/api/overview",
    "/api/system",
    "/api/security",
    "/api/runs",
    "/api/datasets",
    "/api/knowledge",
):
    with urllib.request.urlopen(base + path, timeout=15) as response:
        payload = json.load(response)
    print(f"{path}: ok ({len(json.dumps(payload))} bytes)")
print("service smoke: ok")
PY
