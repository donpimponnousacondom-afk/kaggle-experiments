#!/usr/bin/env bash
# Run in a new scratch directory with standalone.gguf present.
set -euo pipefail
: "${A:?Set A to the unpatched build directory}"
: "${B:?Set B to the patched build directory}"
: "${SOURCE:?Set SOURCE to the llama.cpp source directory}"
here=$(cd "$(dirname "$0")" && pwd)
[[ -f standalone.gguf ]] || { echo "Missing standalone.gguf" >&2; exit 1; }
[[ ! -e 1-0.bin ]] || { echo "Choose a clean scratch directory" >&2; exit 1; }
c++ -std=c++17 -O2 -Wall -Wextra -I"$SOURCE/include" -I"$SOURCE/ggml/include" "$here/draft-bench.cpp" \
    -L"$A/bin" -lllama -lggml -Wl,-rpath-link,"$A/bin" -o draft-bench
for seq in 1 2; do
    run=0
    for b in "$A" "$B" "$B" "$A"; do
        CUDA_VISIBLE_DEVICES=0 LD_LIBRARY_PATH="$b/bin:${LD_LIBRARY_PATH:-}" \
            ./draft-bench "$b/bin" standalone.gguf "$seq-$run.bin" 1 80 "$seq" > "$seq-$run.txt"
        run=$((run+1))
    done
    for run in 1 2 3; do
        python "$here/compare.py" "$seq" "$seq-0.bin" "$seq-$run.bin"
    done
done
python - <<'PY'
import numpy as np
for seq in (1, 2):
    times = [np.loadtxt(f"{seq}-{run}.txt") for run in range(4)]
    for n in (2, 3, 4, 5, 6, 8):
        def ms(passes):
            rows = np.vstack([times[i] for i in passes])
            sample = rows[rows[:,1] == n, 3]
            assert len(sample) == 160
            return np.median(sample) / 1000
        base, patched = ms((0,3)), ms((1,2))
        print(seq, n, base, patched, 100 * (patched / base - 1))
PY
