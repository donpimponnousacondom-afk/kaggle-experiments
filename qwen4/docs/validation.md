# What we verified for the public notebook

The historical inference tests ran on Kaggle workers with two Tesla T4s and a private launcher. We rebuilt the notebook to fetch its dependencies from pinned public sources. We tested the build, restore and command-line options for v0.1.0 on Kaggle CPU workers. **We have not run the entire public notebook from cold start through a GPU-generated answer.**

| Check | Result |
|---|---|
| Public build with no private inputs | Built llama.cpp, fetched the pinned CUDA modules and produced the 40,282-row draft. |
| Draft identity | The complete 308,353,568-byte file matched the SHA-256 of the historical draft. |
| Target source URLs | Both endpoints returned valid GGUF headers and the expected sizes for byte-range requests. The full weights were tested via mounted inputs. |
| Restore on a second CPU worker with Internet disabled | The 1,438,822,400-byte kit restored successfully. Both Q6 shards passed full SHA-256 checks while copying 50,947,469,600 bytes. |
| Command-line compatibility | All 35 flags were present in server help. The launch command reached device selection and rejected `CUDA0` on the CPU worker, as expected. |
| Executable comparison | The machine-code sections matched for all eight checked files. The CUDA plugin matched byte for byte. Six read-only data sections differed. |
| Benchmark input reconstruction | Four LiveCodeBench prompts, two synthetic Python prompts and one warm-up matched the recorded hashes. |
| Optional skip patch | 216/216 randomized CPU selector comparisons passed with address and undefined-behavior checks. |

## Notebook startup in v0.1.1

We reproduced the reported `NameError` in v0.1.0 by skipping the server setup cell. In v0.1.1, **Prepare and launch** defines `require_t4s` and the other helpers before calling them. The server code, model settings and measurements are unchanged.

The [local regression test](../tests/test_release.py) runs the settings and launch cells in a fresh Python namespace. With one simulated T4 it reaches the two-card check and stops before downloading weights. Running the launch cell without settings gives instructions for recovery. These checks use no Kaggle GPU time.

## Why the library path matters

Our first restore probe invoked the relocated server without the library directory and exited **127** because the dynamic loader could not find `libllama-server-impl.so`. The notebook prepends the kit’s own runtime directory to `LD_LIBRARY_PATH` and verifies the server after moving the kit. A negative control reproduced exit 127 without that path. The corrected probe exited 0.

## How we compared builds

The notebook uses [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/tree/b13171), a [frozen DFlash2 diff](../patches/qwen4-dflash2-upstream.patch) and the original CUDA 12.8 plugins. Both builds compiled the server with GNU 13.3.0 on Linux x86-64. [The build code](../src/build.py) records the source and build directory layout and checks the contents of all eight source files changed by the feature patch.

We compared the published recipe’s rebuilt files against the archived runtime using whole-file SHA-256 and GNU `objcopy` for the `.text` and `.rodata` sections. A preliminary build using different temporary directory lengths produced differences even in `.text`. Reproducing the original directory layout yielded the [recorded results](../data/build-audit.csv). Full hash matches make extracting separate section hashes redundant. The CUDA row therefore omits those two hashes.

Some file contents still vary between builds. Equal machine code is useful evidence of build compatibility but cannot establish full binary identity, GPU stability or model quality. Use the SHA-256 printed by **your own** CPU build when restoring a private kit.

## Recheck without a GPU

From the repository root in an isolated Python 3.12 environment with Cairo, DejaVu Sans and Git installed, run

```sh
python -m pip install -r qwen4/requirements-dev.txt
python qwen4/scripts/make_notebook.py --check
python -m pytest -q
ruff check .
python -m qwen4.scripts.analysis
python -m qwen4.scripts.figures
```

For the optional source and C++ tests, see [the patch guide](../patches/README.md). Local checks use tiny synthetic fixtures. Running the public notebook with the default accelerator settings is a separate, quota-consuming operation.
