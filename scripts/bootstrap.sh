#!/usr/bin/env bash
# Fetch llama.cpp and the GGUF models Graile needs. Safe to re-run.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODELS_DIR="${GRAILE_MODELS_DIR:-$ROOT/.tools/models}"
LLAMA_DIR="$ROOT/.tools/llama"
LLAMA_BIN="$LLAMA_DIR/llama-server"

if [ "${GRAILE_SKIP_DOWNLOAD:-0}" = "1" ]; then
  echo "bootstrap: GRAILE_SKIP_DOWNLOAD=1, skipping downloads"
  exit 0
fi

mkdir -p "$MODELS_DIR" "$LLAMA_DIR"

if [ ! -x "$LLAMA_BIN" ] && [ -z "${GRAILE_LLAMA_SERVER:-}" ]; then
  echo "bootstrap: locating a llama.cpp CPU release…"
  ARCHIVE="$ROOT/.tools/llama.tar.gz"
  URL="$(python3 - <<'PY'
import json, urllib.request
req = urllib.request.Request(
    "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=20",
    headers={"User-Agent": "graile-bootstrap"},
)
with urllib.request.urlopen(req, timeout=30) as response:
    releases = json.load(response)
for release in releases:
    for asset in release.get("assets", []):
        name = asset["name"]
        if "bin-ubuntu-x64" in name and "cuda" not in name and "vulkan" not in name:
            print(asset["browser_download_url"])
            raise SystemExit
raise SystemExit("no ubuntu-x64 asset found")
PY
)"
  curl -L --fail --retry 3 -o "$ARCHIVE" "$URL"
  tar -xzf "$ARCHIVE" -C "$LLAMA_DIR" --strip-components=1
  rm -f "$ARCHIVE"
  echo "bootstrap: llama-server installed at $LLAMA_BIN"
fi

download() {
  local url="$1" dest="$2" label="$3"
  if [ -s "$dest" ]; then
    echo "bootstrap: $label already present"
    return
  fi
  echo "bootstrap: downloading $label (this can take a few minutes)…"
  curl -L --fail --retry 3 -C - -o "$dest.part" "$url"
  mv "$dest.part" "$dest"
}

download \
  "https://huggingface.co/bartowski/Qwen_Qwen3-4B-Instruct-2507-GGUF/resolve/main/Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf?download=true" \
  "$MODELS_DIR/Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf" \
  "Qwen3 4B Instruct Q4_K_M"

download \
  "https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF/resolve/main/nomic-embed-text-v1.5.Q8_0.gguf?download=true" \
  "$MODELS_DIR/nomic-embed-text-v1.5.Q8_0.gguf" \
  "Nomic Embed v1.5 Q8_0"

echo "bootstrap: ready — $("$LLAMA_BIN" --version 2>/dev/null | head -1 || true)"
