# What this is? This goes from 52.01 TPS to 72.01 TPS, may the code be with you!

## Qwen4-35B-A3B on Kaggle T4 ×2

TPS means generated tokens per second during decoding. These figures come from six paired short prompts with the same Q6 model and DFlash2 draft.

[**Download Qwen4-T4.ipynb**](https://github.com/donpimponnousacondom-afk/kaggle-experiments/releases/download/qwen4-t4-v0.1.1/Qwen4-T4.ipynb) · [View the notebook](Qwen4-T4.ipynb) · [Performance](docs/results.md) · [Output quality](docs/quality.md) · [llama.cpp patches](patches/README.md)

> [!WARNING]
> This is an experimental, single-user launcher. We ran short tests on two Tesla T4s. The weekly GPU allowance ran low before we could establish long-session stability or reliable coding accuracy. Memory pressure, timeouts, truncated answers and repetition are possible.

## Start here

1. Import [the notebook](https://github.com/donpimponnousacondom-afk/kaggle-experiments/releases/download/qwen4-t4-v0.1.1/Qwen4-T4.ipynb) into a private Kaggle notebook. Enable Internet and select **GPU T4 ×2**. No other files are required.
2. Leave `PROFILE = "q6-ram"` and run all cells. The worker builds llama.cpp, prepares a small draft, verifies both Q6 shards and starts a server on `127.0.0.1`. A cold start can take many minutes. Do not copy model weights to your laptop.
3. Change the question in **Try it**. For a longer reasoning answer, run the following in a new cell.

```python
print(session.chat("Explain a stable sort and give one short Python example.", max_tokens=4096))
```

The example in the notebook uses `effort="off"` to return quickly. The default helper uses `"xhigh"`. The maximum output allowance includes reasoning. The prompt, chat history and output together must fit **57,344 tokens**. A short answer is a poor speed benchmark.

### Choose a profile

| Setting | `q6-ram` · default | `q6` · fallback |
|---|---|---|
| N-gram table | Load the whole Q8_0 table into host RAM | Read mapped rows on demand |
| Server flags | `--load-mode none --lazy-mode off` | `--load-mode mmap --lazy-mode on` |
| Matched decode rate | 72.01 tokens/s | 52.01 tokens/s |
| With prompt and streaming | 68.60 tokens/s | 48.68 tokens/s |
| Requirements | About 25 GB of available host RAM | Can tolerate less available host RAM |

These rates came from a warm comparison with six short prompts. They exclude staging and startup. Clocks differed between the two runs. Both settings stage the verified weights on the worker, even when read-only inputs are attached.

The [optional six-prompt replay](docs/replay.md) measures both profiles. The [release validation report](docs/validation.md) distinguishes the historical GPU campaign from the independent CPU checks of this notebook.

![All six short Q6 output pairs matched. The comparison also shows a change in average GPU clock.](figures/q6-pairs.png)

### How it fits

Qwen4 uses short token sequences to look up extra embeddings. The second model shard holds the large table. Both profiles keep that table on the CPU side and split the model’s transformer layers across the GPUs. Loading the entire table into RAM removes many small reads during generation at the cost of host memory.

DFlash2 proposes up to three tokens at a time. Its proposal head has **40,282 rows**, selected with [Rhyolite’s vocabulary list](https://github.com/Nesbesss/rhyolite/blob/33ab33d520c2c3728ef29a911a8374d6ca89655b/data/draft-vocab/qwen4-mtp.txt). The Q6 target still checks proposals with its **248,320-token** vocabulary and **eight active experts**. The notebook uses llama.cpp’s probabilistic verification. This recipe runs on CUDA through llama.cpp. Rhyolite supplied the shortlist and ideas for separate experiments.

The draft head and the Q6 target head contain different weights. To recreate the measured draft, the builder reads a **417 MB** range from the [pinned ISTA-DASLab shard](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/tree/5ad37d0645bfce69cab202c1077fad1243e25bed). It verifies the byte range and the final draft digest. The target weights come from [Unsloth UD-Q6_K](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q6_K).

## Save GPU time

**Build once on CPU.** In a private notebook with Internet enabled and the accelerator off, set `PREPARE_ONLY = True` and use **Save Version** to run all cells. Verify that `qwen4-t4-b13171-kit.tar` appears in the saved output and copy the printed `KIT_SHA256`. The archive contains the compiled server, CUDA libraries and draft. A test build took about nine minutes and produced a 1.44 GB archive. Keep it private.

**Reuse the build.** Attach your saved notebook output to a GPU notebook. Set `PREPARE_ONLY = False` and paste the digest into `KIT_SHA256`. The archive contains executable code. Use only a build you trust. If you rebuild, use the new digest.

**Reuse the weights.** If the following files are already available in a private Kaggle Model or Dataset, attach it as an input. Preserve both original names. Verify your saved resource before deleting any other copy. The notebook prefers matching mounted files, copies them to worker scratch while hashing and downloads only missing shards. With both shards and the verified build attached, no Internet connection is needed.

| File in [the pinned revision](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q6_K) | Bytes |
|---|---:|
| `Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf` | 29,186,981,984 |
| `Qwen4-35B-A3B-UD-Q6_K-00002-of-00002.gguf` | 21,760,487,616 |

[Source URLs and SHA-256 pins](src/assets.py) also cover the draft, its output matrix, the runtime and the CUDA plugins. The notebook does not upload weights, start paid services or read Kaggle Secrets. A cold start without inputs needs Internet. Scratch space disappears when the worker is discarded.

## Use it interactively

```python
history = [{"role": "user", "content": "Explain a trie with two example words."}]
answer = session.chat(history, cache_prompt=True, max_tokens=2048)
history.append({"role": "assistant", "content": answer})
history.append({"role": "user", "content": "Draw that example as an ASCII tree."})
reply = session.complete(history, cache_prompt=True, max_tokens=2048)
print(reply["choices"][0]["message"]["content"])
print(reply["choices"][0]["finish_reason"], reply["usage"])
```

For follow-ups, send the full message history and request prompt reuse on every turn. `session.base_url` exposes an OpenAI-compatible endpoint to other code on the same worker. Keep it on loopback. Inspect generated programs before executing them.

Call `session.close()` when finished. Save any results you need and stop the Kaggle session to stop GPU billing against your quota. The notebook keeps no chat database.

## Troubleshooting

| Symptom | What to check |
|---|---|
| An older notebook says `require_t4s` is undefined | Import [v0.1.1](https://github.com/donpimponnousacondom-afk/kaggle-experiments/releases/download/qwen4-t4-v0.1.1/Qwen4-T4.ipynb) into a new private notebook. Copy over your settings, reattach any saved inputs and choose **Run All**. The launch cell now defines its own helpers. |
| The RAM check fails | Close other memory-heavy activity on this worker or change `PROFILE` to `"q6"`. Rerun settings and launch. |
| CUDA runs out of memory | Confirm two T4s are visible and one server is running. Keep the shipped window. All seven direct-RAM attempts at 114,688 slots failed. |
| No reply or `finish_reason="length"` | Reasoning can consume the allowance before a visible answer. Try a short request with `effort="off"` or increase `max_tokens` within the window. |
| A hash or range check fails | Check the pinned revision and exact filenames. Restore a verified input. If range requests are unavailable, attach the pinned IQ3 first shard or prepare the kit on a worker with Internet. Keep verification enabled. |
| The server fails to start | Read the final lines of `~/.cache/qwen4-t4-v1/qwen4-server.log`. A failed compile writes `build.log` in the same cache. Verify the kit digest and restart the notebook after a failed import. |
| The port is busy | Close the previous session you started or change `PORT`. Avoid stopping unrelated processes. |

## Explore the experiments

[Results and caveats](docs/results.md) · [Quality and output budgets](docs/quality.md) · [Full speed log](speed-notes.md) · [Data catalogue](data/README.md) · [Patch instructions](patches/README.md) · [Notices](NOTICE.md)

The public notebook includes the two Q6 modes above. The research archive also covers other quantizations, longer windows, speculative samplers, routing changes and kernel tests. Each has its own evidence and limitations.
