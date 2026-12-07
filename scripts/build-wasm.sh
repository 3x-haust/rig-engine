#!/usr/bin/env bash
# Build dist/rig-engine.{mjs,wasm} with the repo-local emsdk.
# Usage: scripts/build-wasm.sh [extra cmake -D options]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EMSDK_DIR="${EMSDK_DIR:-$ROOT/.emsdk}"
if ! command -v emcmake >/dev/null 2>&1; then
  if [ -f "$EMSDK_DIR/emsdk_env.sh" ]; then
    # shellcheck disable=SC1091
    source "$EMSDK_DIR/emsdk_env.sh" >/dev/null 2>&1
  else
    echo "emsdk not found. Install it locally:" >&2
    echo "  git clone https://github.com/emscripten-core/emsdk.git .emsdk && .emsdk/emsdk install latest && .emsdk/emsdk activate latest" >&2
    exit 1
  fi
fi
BUILD_DIR="${BUILD_DIR:-$ROOT/build/wasm}"
OUT_DIR="${OUT_DIR:-$ROOT/dist}"
mkdir -p "$BUILD_DIR" "$OUT_DIR"
emcmake cmake -S "$ROOT" -B "$BUILD_DIR" -G Ninja -DCMAKE_BUILD_TYPE=Release "$@" >/dev/null
cmake --build "$BUILD_DIR"
NAME="$(grep -E '^RIG_OUTPUT_NAME' "$BUILD_DIR/CMakeCache.txt" | cut -d= -f2)"
cp "$BUILD_DIR/$NAME.mjs" "$BUILD_DIR/$NAME.wasm" "$OUT_DIR/"
ls -la "$OUT_DIR/$NAME.mjs" "$OUT_DIR/$NAME.wasm"
