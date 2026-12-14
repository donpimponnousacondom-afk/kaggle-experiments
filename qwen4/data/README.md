# Measurement catalogue

[Speed analysis](../docs/results.md) · [Quality methods](../docs/quality.md) · [Source patches](../patches/README.md)

All tables are UTF-8. Rates are generated tokens per second. Durations ending in `_s`, `_ms` or `_us` use seconds, milliseconds or microseconds. Percentages in `_pct` columns run from 0 to 100 for shares. A gain can be negative or exceed 100%. Empty cells mean unavailable or inapplicable. Raw data stays available for settings we rejected.

## Speed campaign

| File | Contents |
|---|---|
| [speed-steps.csv](speed-steps.csv) | Primary record. 927 rows across 27 studies. Filter out `stage=warmup` for 902 timed continuations. Includes failed quick checks and configuration snapshots. |
| [speed-failures.csv](speed-failures.csv) | Setup and request errors, including attempts with no usable timing. These are separate from the 902 timed continuations. |
| [speed-pairs.csv](speed-pairs.csv) · [speed-writing.csv](speed-writing.csv) | Matched reasoning and direct Python cases, including order and extra controls when recorded. |
| [speed-standard.csv](speed-standard.csv) | Pairs retaining standard target settings. Includes the six matched Q6 RAM pairs and five repetitions of the IQ3 comparison. |
| [speed-confirmations.csv](speed-confirmations.csv) | Selected candidates on confirmation prompts. Reasoning rows only. Combining these with the corresponding Python cases changes the pooled rates. |
| [loads.csv](loads.csv) · [wide-attempts.csv](wide-attempts.csv) | Q6 load observations extracted from startup events and all 15 non-warm-up attempts at 114,688 slots. The one-time staging duration appears once per study. A server launch may serve several attempts. |
| [speed-phases.csv](speed-phases.csv) | Per-cycle breakdown and CUDA copy intervals. Transfer time overlaps other phases. |
| [speed-matrices.csv](speed-matrices.csv) | Matrix shape, latency, numerical checks, test order and repeated operation timings. |

### How to read an individual row

- `run` identifies a study. `step` names one configuration or repetition. `stage` distinguishes selection, control, confirmation, diagnostics and writing. `arm=A` denotes a reference, `B` a candidate and `C` an additional baseline where present. The same letter can mean a different setting in another study.
- `config` and `changes` contain JSON. `depth` is the maximum proposal length. `card` identifies the draft GPU. `ctx` is allocated capacity. `limit` is the requested generation budget. `tokens` is the actual generated length.
- `seconds` is server decode time. `elapsed` covers the request, including prompt processing and streaming. Compute pooled rates by dividing total tokens by total seconds. Arithmetic averages of per-question rates answer a different question.
- `prompt_sha` and `digest` identify the prompt and the combined reasoning and visible output. `library` and `plugin` identify runtime builds. These hashes support matching without distributing private text.
- `usable` records the quick checks at collection time. Some rows lack a textual reason for exclusion. `repeat_pct` measures duplicate windows of ten words or punctuation marks, stepped by three. Syntax, formatting and repeat checks are distinct from hidden-test grading.
- The six headline comparisons use complete pairs only. [The analysis module](../scripts/analysis.py) checks identities, seeds, token allowances, token counts and the usable flag before pooling.

### Recreate the Q6 headline

From the repository root, run the following with Python 3.12. This reads only the published CSV.

```python
import csv

with open("qwen4/data/speed-standard.csv", newline="") as stream:
    pairs = [row for row in csv.DictReader(stream) if row["run"] == "ram-q6"]
assert len(pairs) == 6 and all(row["identical"] == "True" for row in pairs)
tokens = sum(int(row["tokens"]) for row in pairs)
before = tokens / sum(float(row["base_s"]) for row in pairs)
after = tokens / sum(float(row["standard_s"]) for row in pairs)
print(f"{before:.2f} → {after:.2f} tokens/s  {100 * (after / before - 1):+.1f}%")
```

## Earlier server comparisons

| File | Contents |
|---|---|
| [paired-speed.json](paired-speed.json) | Earlier IQ3 paired server runs, including A/B/B/A order, cold passes, intervals and text matches. Use the final two passes for the warm skip-patch comparison. |
| [draft-settings.csv](draft-settings.csv) · [pilot-settings.csv](pilot-settings.csv) · [confirmation.csv](confirmation.csv) | Draft vocabulary, placement, depth, proposal policy and sampler sweeps on short coding prefixes. |
| [components.csv](components.csv) · [fixed-screen.csv](fixed-screen.csv) · [q6-screen.csv](q6-screen.csv) · [speed-screen.csv](speed-screen.csv) | Small screening runs. Startup order and card clocks can dominate these numbers. |
| [draft-timing.csv](draft-timing.csv) · [draft-parity.csv](draft-parity.csv) | Isolated DFlash2 block timings and selector comparisons after aligning by target ID. The block includes one anchor in addition to the draft depth. |
| [cuda-comparisons.json](cuda-comparisons.json) · [glu-operations.csv](glu-operations.csv) | CUDA integration experiments and isolated activation-fusion timings. |
| [rejection-fixture.csv](rejection-fixture.csv) | Synthetic sampling checks at several levels of overlap between draft and target token sets. |
| [build-audit.csv](build-audit.csv) | File, machine-code and read-only section matches for the eight binaries in the [release comparison](../docs/validation.md). |
| [draft-coverage.csv](draft-coverage.csv) | Frequency and probability coverage of candidate draft token lists. |

## Context and quality

| File | Contents |
|---|---|
| [q6-context.csv](q6-context.csv) | Q6 plain and DFlash2 retrieval tests, including a failed configuration. `input_tokens` is measured input length. |
| [context-summary.csv](context-summary.csv) · [context-turns.csv](context-turns.csv) | IQ3 window experiments and turn-by-turn retrieval, follow-up, cache and edited-reply measurements. |
| [functional-checks.csv](functional-checks.csv) | Earlier exact-answer and tool-use smoke checks. A row is scoped to the named configuration. |
| [coding-runs.csv](coding-runs.csv) · [coding.json](coding.json) | Six earlier LiveCodeBench configurations and 120 graded attempts. `budget_49152` counts requests assigned that output allowance. |
| [coding-by-problem.csv](coding-by-problem.csv) · [coding-retries.csv](coding-retries.csv) | Problem IDs, seeds, caps, grades and timings. Five additional retries are kept separate from first-attempt grades. |
| [bf16-agreement.csv](bf16-agreement.csv) · [paired-fidelity.csv](paired-fidelity.csv) | Fixed-continuation top-1 agreement, KL divergence, perplexity ratios and paired differences with intervals. A private notebook identifier was removed. |
| [humaneval-reference.json](humaneval-reference.json) | Checker revision, task selection and harness self-test on reference solutions. This file carries no Qwen4 generation score. |

The [full lab notes](../speed-notes.md) describe the comparisons in order. Download the [speed report](https://github.com/donpimponnousacondom-afk/kaggle-experiments/releases/download/qwen4-t4-v0.1.0/speed.html) and [earlier results](https://github.com/donpimponnousacondom-afk/kaggle-experiments/releases/download/qwen4-t4-v0.1.0/results.html) to interact with them offline. The reports contain embedded snapshots of their respective studies. The CSVs are the source for the static figures.

The repository excludes weights, compiled artifacts, notebook logs, private resource handles, benchmark statements, test inputs, expected answers, model-generated code and reasoning text. It supports recalculation from measurements and rerunning the two notebook profiles. Recreating every batch would additionally require the original benchmarks and an equivalent worker allocation.
