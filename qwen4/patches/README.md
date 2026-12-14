# The llama.cpp experiments

The notebook runs **[b13171](https://github.com/ggml-org/llama.cpp/tree/b13171) plus [Qwen4 feature capture](qwen4-dflash2-upstream.patch)**. The other patches are independent research artifacts. The notebook leaves them off.

## Skip one unused DFlash2 projection

[Read the unpublished patch](dflash2-skip-anchor.patch) · [Original source](https://github.com/ggml-org/llama.cpp/blob/8ea3a8cca4b68d767486c86d16d291d6884ffcd3/src/models/dflash2.cpp) · [Timing data](../data/draft-timing.csv) · [Numerical comparisons](../data/draft-parity.csv)

DFlash2 starts a block with a token the target already knows. The selector uses that token's ID directly. For a single sequence with at least two tokens and no requested logits, the patch skips the output projection and selector gate for that first row. Attention still sees the row. The embedding output and selector layout stay intact. Multiple sequences and requests for logits use the original path.

![At depth three, isolated draft latency fell 8.6 percent and measured warm server throughput rose 1.1 percent.](../figures/anchor.png)

**Why the smaller gain in the server?** One block saved about 0.56 ms. The target still has to verify the proposals. Feature transfer, sampling and the rest of the decoding cycle also take time. Saving a fraction of a millisecond in one part of that cycle had a modest effect on total throughput.

The server test used an IQ3 target, BF16 lookup, full-vocabulary Q8_0 draft on GPU 1, depth three, F16 KV and one slot. The Q6 notebook uses a different draft and omits the skip. No part of the notebook’s 38.4% figure is credited to this patch.

| Pass | Baseline A | Patched B | Patched B | Baseline A |
|---|---:|---:|---:|---:|
| Decode tokens/s | 59.09 | 72.21 | 72.19 | 71.40 |

The first baseline ran at lower GPU clocks. The [raw paired report](../data/paired-speed.json) retains the full order, including a pooled +11.66% affected by that cold pass. The last two passes used the same 12 prompts in reverse order. Their **71.40 → 72.19 tokens/s** result has only one warm control pass. All 12 texts matched across the four passes. This sample is too small to claim a repeatable gain on other cards.

The early [multi-sequence prototype](lab/multi-anchor-prototype.patch) could make two-sequence blocks slower by crossing a CUDA kernel selection threshold. The single-sequence version avoids that regression. We have no upstream submission or endorsement for this change.

### Run the CPU checks

Use Linux with a C++17 compiler, Git, CMake, Ninja, curl, a Python 3.12 environment and the [development dependencies](../requirements-dev.txt). From the repository root, run

```sh
bash qwen4/patches/anchor/run_cpu.sh
```

The script downloads the pinned [8ea3a8c source](https://github.com/ggml-org/llama.cpp/tree/8ea3a8cca4b68d767486c86d16d291d6884ffcd3), checks SHA-256, applies only the skip patch, builds the llama library with address and undefined-behavior sanitizers, and creates three tiny random fixtures in temporary storage. To reuse a source archive, set `LLAMA_ARCHIVE` to its path. No GPU or model download is needed.

[The test](anchor/test-anchor.cpp) compares the selector with all logits requested against no logits, partial logits and another selector-only pass. It covers block sizes 1–8, sequence counts 1, 2 and 4, and heads of 128, 64 and 32 rows. The release check passed **216/216** comparisons. Candidate IDs must agree exactly and the absolute score tolerance is `1e-5`.

### Reproduce isolated GPU timing

This harness requires a CUDA build environment. Run it on a machine that already has the input weights. The measured GPU runs used the b13171 CUDA backend with the same Qwen4 feature capture on both sides. The isolated test has no target context, prefill or target verification.

1. Prepare two separate, disposable source directories at [b13171](https://github.com/ggml-org/llama.cpp/tree/b13171). Apply the feature capture to each using the helper below. Apply `dflash2-skip-anchor.patch` to the second one only. For a source-only check without Qwen4 capture, the patch also applies directly at [8ea3a8c](https://github.com/ggml-org/llama.cpp/tree/8ea3a8cca4b68d767486c86d16d291d6884ffcd3).
2. Set `A_SRC`, `B_SRC` to those source directories and `A`, `B` to two empty build directories. Set `PATCHES` to the absolute path of this directory. Use absolute paths throughout.

```sh
git -C "$B_SRC" apply "$PATCHES/dflash2-skip-anchor.patch"
build_one() {
    cmake -S "$1" -B "$2" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
        -DCMAKE_CUDA_ARCHITECTURES=75-real -DGGML_BACKEND_DL=ON \
        -DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=ON
    cmake --build "$2" --target llama ggml-cuda ggml-cpu -j 4
}
build_one "$A_SRC" "$A"
build_one "$B_SRC" "$B"
export SOURCE="$A_SRC" A B
export PYTHONPATH="$SOURCE/gguf-py"
```

3. In an empty scratch directory, set `DRAFT` to [the Q8_0 DFlash2 draft](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/MTP) and `TARGET` to [the first IQ3_XXS shard](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/tree/5ad37d0645bfce69cab202c1077fad1243e25bed). Bind the shared input and output weights. Keep the resulting model private.

```sh
python "$PATCHES/anchor/bind.py" "$DRAFT" "$TARGET" standalone.gguf
echo "e9b35848ac585bf6409fbb0a0be60ccb8c58cb4f728c1abd98a52ec0484b8f32  standalone.gguf" | sha256sum --check
bash "$PATCHES/anchor/timing.sh"
```

The [harness](anchor/draft-bench.cpp) uses assertions during setup. Keep assertions enabled. It warms up 12 times and measures 80 blocks for each shape and pass, in A/B/B/A order. The [comparison](anchor/compare.py) aligns both axes of the transition matrix by token ID. All 352 single-sequence and 704 two-sequence positions retained the same top-16 sets and greedy choices in each comparison. The largest observed absolute difference was 3.815 × 10⁻⁶. Near-tied scores can still change a sampled trajectory.

## Notebook compatibility patch

[Qwen4 DFlash2 support](https://github.com/ggml-org/llama.cpp/pull/33695) supplies target features to the draft. The notebook downloads the [pinned comparison](https://github.com/ggml-org/llama.cpp/compare/78ab1ed222410777bc1431254de47f2fae04428f...a659fb2e6456dc0390f723425e8516f10fdd5a1f.diff) and checks it against the archived diff. One source hunk predates a change in b13171. The helper resolves that single conflict and verifies all eight resulting files. Use a fresh disposable b13171 source tree. Run the following from the experiments repository root for each copy, setting `SRC` to that source directory.

```sh
python - "$SRC" <<'PY'
import sys
from pathlib import Path
from qwen4.src.build import apply_capture
apply_capture(Path(sys.argv[1]), Path("qwen4/patches/qwen4-dflash2-upstream.patch"))
PY
```

## Research archive

[Check the pinned patch bases](../scripts/check_patches.py) from the repository root with `python -m qwen4.scripts.check_patches`. It downloads three verified source archives into temporary storage. Pass `--archives /path/to/cache` to reuse them. The check verifies that each diff applies independently. It covers 21 files, including the skip patch against two bases. Only the CPU selector test above compiles its patch as part of these checks.

| Base | Files | Purpose |
|---|---|---|
| b13171 with feature capture | [lab](lab/lab-stock.patch), [live](lab/live-stock.patch), [pace](lab/pace-stock.patch) | Separate sampler experiments. Some settings change acceptance probabilities and output quality. |
| [Speed fork at 8e0ada4](https://github.com/potto007/llama.cpp/tree/8e0ada4d3a1fd96d24d327634b6e03d0172760a8) | [lab](lab/lab-fast.patch), [live](lab/live-fast.patch), [pace](lab/pace-fast.patch), [device selection](h2d-device.patch) | Alternate runtime builds and a fix to select the stream’s owning GPU before a deferred copy. |
| b13171 with feature capture | [placement](lab/hc.patch), [lookup cache](lab/ple-t4.patch), [compact draft](lab/compact-draft.patch), [draft cache](lab/draft-cache.patch) | Test data placement and avoid redundant work. See the [credits](../NOTICE.md) for upstream origins. |
| b13171 with feature capture | [cycle timings](lab/phases.patch), [sampler](lab/sampler.patch) | Instrument or modify individual phases. |
| b13171 CUDA backend | [copies](lab/transfer.patch), [matrix dispatch](lab/cross.patch), [GLU](lab/glu.patch), [lookup](lab/lookup.patch), [router](lab/router.patch) | Profiling and CUDA kernel experiments. |

These files preserve the experiments, including abandoned ideas. The sampler diffs overlap. Use a fresh source tree per variant. Combining the directory into one patch set is unsupported. Read the [detailed measurement log](../speed-notes.md) before interpreting the results.
