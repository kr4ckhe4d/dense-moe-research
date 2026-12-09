#!/usr/bin/env bash
# Build tools/mtp_dump against an existing shared-library llama.cpp build (default ~/llama.cpp, built
# with BUILD_SHARED_LIBS=ON). Measured with ~/llama.cpp at eb30917a3 (build 13150).
set -euo pipefail
L=${LLAMA_DIR:-$HOME/llama.cpp}
cd "$(dirname "$0")"
g++ -O2 -std=c++17 mtp_dump.cpp -I"$L/include" -I"$L/ggml/include" -L"$L/build/bin" \
    -lllama -lggml -lggml-base -Wl,-rpath,"$L/build/bin" -o mtp_dump
echo "built tools/mtp_dump against $L ($(git -C "$L" log --oneline -1))"
