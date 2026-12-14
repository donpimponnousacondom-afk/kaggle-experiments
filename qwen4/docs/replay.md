# Rerun the six timing prompts

[Download replay.py](https://github.com/donpimponnousacondom-afk/kaggle-experiments/releases/download/qwen4-t4-v0.1.1/replay.py) · [Inspect the code](../replay.py) · [Original paired measurements](../data/speed-standard.csv)

This optional script exercises the two notebook profiles on the same six prompts, with the original settings and caps. The regular notebook works without this file. A replay uses extra GPU time. Build and verify the notebook first.

## Use the script

1. Launch the [notebook](../README.md) with `PROFILE = "q6-ram"`. Leave Internet on for this test.
2. Open [replay.py](../replay.py), copy its **entire source** into a new code cell and run it. This defines the replay functions. Alternatively attach the file as a private Kaggle input and import it from the path Kaggle shows you.
3. In a separate cell, run the following. Starting the second server closes the first. Keep both sets of results in this notebook session.

```python
tasks = prepare()
ram = measure(session, tasks)
session.close()
session = ChatSession(kit, model, "q6", PORT)
try:
    on_demand = measure(session, tasks)
    print(compare(on_demand, ram))
finally:
    session.close()
```

The replay retrieves [a pinned 134 MB LiveCodeBench file](https://huggingface.co/datasets/livecodebench/code_generation_lite/tree/0fe84c3912ea0c4d4a78037083943e8f0c4dd505) and reads three strings from [its prompt formatter](https://github.com/LiveCodeBench/LiveCodeBench/blob/28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24/lcb_runner/prompts/code_generation.py). It checks both source hashes. It reads question text, IDs and starter code in memory. It never unpacks tests, executes the downloaded formatter or runs generated programs. Two synthetic Python tasks are defined in the script.

The script verifies the six prompt hashes and the separate warm-up hash before generating. It writes one timestamped JSONL file per setting in `/kaggle/working`. Records contain timing, token counts, seeds, IDs and hashes. Keep outputs private. Stop the Kaggle session when finished.

## What to compare

- **Decode throughput** is total generated tokens divided by total server decode seconds. Each setting should generate 8,960 timed tokens. Warm-up, loading and prompt processing are excluded.
- **Matching outputs** counts equal SHA-256 digests of the reasoning followed by visible text across the two profiles. `same_as_archive` also compares a single continuation to the original experiment. Different outputs can result from different hardware or numerical execution, even at a fixed seed.
- If a request ends early, lacks draft activity or has a different budget, `compare` refuses to pool the results. Retain the incomplete record. Do not silently drop it.
- Run a second pass in the opposite profile order if time permits. A cold card can distort a small speed difference. Check clocks and power if results differ substantially.

The original campaign interleaved settings, repeated warm-ups and sampled GPU telemetry. This shorter replay runs one warm-up per setting and reverses the order of the six prompts. It reproduces the inputs and token budgets. It does not recreate the original thermal history. The published rates come from the original campaign. We verified all seven input hashes and tested the parser against recorded metadata and simulated responses. The public replay has not received a fresh timed GPU run.
