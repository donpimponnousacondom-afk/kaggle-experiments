#!/usr/bin/env bash
# Build the isolated anchor change and compare selectors using tiny random weights.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
source_dir="$scratch/source"
build="$scratch/build"
rev=8ea3a8cca4b68d767486c86d16d291d6884ffcd3
digest=7d0c06824c0735f2d4bc701995274667e49d01608db83c3ac53fd378aa4ae044
archive=${LLAMA_ARCHIVE:-}
if [[ -z "$archive" ]]; then
    archive="$scratch/llama.tar.gz"
    curl -fsSL --retry 3 "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$rev" -o "$archive"
fi
printf "%s  %s\n" "$digest" "$archive" | sha256sum --check
mkdir "$source_dir"
tar -xzf "$archive" -C "$source_dir" --strip-components=1
git -C "$source_dir" apply "$here/../dflash2-skip-anchor.patch"
PYTHONPATH="$source_dir/gguf-py" python "$here/tiny.py" "$scratch/inputs"

cmake -S "$source_dir" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Debug \
    -DCMAKE_C_FLAGS_DEBUG="-O0 -g0" -DCMAKE_CXX_FLAGS_DEBUG="-O0 -g0" \
    -DGGML_NATIVE=OFF -DGGML_CUDA=OFF -DLLAMA_BUILD_COMMON=OFF \
    -DLLAMA_SANITIZE_ADDRESS=ON -DLLAMA_SANITIZE_UNDEFINED=ON -DBUILD_SHARED_LIBS=ON
cmake --build "$build" --target llama -j "${JOBS:-3}"

c++ -std=c++17 -O0 -fsanitize=address,undefined -fno-omit-frame-pointer \
    -I"$source_dir/include" -I"$source_dir/ggml/include" "$here/test-anchor.cpp" \
    -L"$build/bin" -lllama -lggml -Wl,-rpath-link,"$build/bin" -o "$scratch/check"
export LD_LIBRARY_PATH="$build/bin:${LD_LIBRARY_PATH:-}"
export UBSAN_OPTIONS=halt_on_error=1
"$scratch/check" "$scratch/inputs/tiny-full.gguf" "$scratch/inputs/tiny-mapped.gguf" \
    "$scratch/inputs/tiny-limited.gguf" 2>"$scratch/errors" || {
    tail -100 "$scratch/errors" >&2
    exit 1
}
