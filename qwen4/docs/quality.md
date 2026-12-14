# Are faster answers still good?

The **Q6 RAM** speed test reproduced all six on-demand outputs byte for byte, including the reasoning. The sample is too small to establish that completed programs behave the same. The strongest comparison would ask both modes to solve the same larger set at equal budgets across multiple seeds and grade every attempt.

The [historical functional checks](../data/functional-checks.csv) contain a Q6 DFlash2 pass on 12 short Python questions and 6 tool calls at 57,344 slots. That test used on-demand reads. The 902-output speed campaign supplied **zero graded Q6 RAM solutions**. Any later follow-up is separate from the earlier 20-problem study.

## What the earlier coding study measured

![Six setups attempted twenty LiveCodeBench tasks each. Plain Q6 passed fifteen. The two IQ3 DFlash2 profiles passed fourteen and twelve respectively.](../figures/coding.png)

The study used a stratified sample of 20 of the 175 LiveCodeBench v6 problems. Each configuration received the same problems with one fixed seed per problem. A single additional pass moves the reported rate by **five percentage points**.

| Earlier configuration | Passed | Reached output cap | Decode tokens/s over complete attempts |
|---|---:|---:|---:|
| Q6 plain | 15/20 | 2 | 43.39 |
| IQ3 plain | 14/20 | 3 | 44.73 |
| IQ3 + MTP depth 1 | 12/20 | 3 | 52.23 |
| IQ3 + MTP depth 2 | 10/20 | 4 | 51.94 |
| IQ3 + original DFlash2 | 14/20 | 3 | 56.00 |
| IQ3 + tuned DFlash2 | 12/20 | 5 | 55.38 |

**Plain Q6** used no draft and a 32,768-slot window. Both DFlash2 rows in the chart used **IQ3**. Each row includes capped attempts as failures. [Run totals](../data/coding-runs.csv) and [per-problem results](../data/coding-by-problem.csv) give the exact output allowance and timing for each attempt.

### Output caps

The solution allowance includes reasoning. Hitting a 24,576-token allowance does not mean the model filled the whole context. The initial limits varied between 24,576 and 49,152 tokens. Both IQ3 DFlash2 configurations used 49,152 tokens per problem.

[Rerunning the five capped tuned cases](../data/coding-retries.csv) with 98,304 tokens and the same seeds recovered two solves, reaching **14/20 with retries**. This changes the budget. The main chart keeps the original scores. The earlier coding runs generated 2,076,823 tokens before those retries.

### The published reference

[ISTA-DASLab’s model card](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/5ad37d0645bfce69cab202c1077fad1243e25bed/README.md#results) reports **70.86% for BF16** and **71.24% for GSQ-RCO IQ3_XXS**. Their [evaluation guide](https://github.com/IST-DASLab/GSQ-RCO-eval#3-run-livecodebench-v6) uses three samples per question, up to 128,000 generated tokens, temperature 1 and top-p 1.

Our paired DFlash2 pilot used xhigh reasoning, temperature 1, top-p 0.95, top-k 20, min-p 0 and a repetition penalty of 1. Each seed was 20261211 plus the zero-based prompt index. Different sampling, budgets and problem sets make a direct percentage-point comparison misleading. No published reference line is drawn through the local scores.

## How close are the quantized targets to BF16?

![Q6 ranked the same token first as BF16 at 98.31 percent of code positions and 95.44 percent overall. IQ3 scored 96.04 and 90.11 percent.](../figures/fidelity.png)

The [Basalt quality reference](https://huggingface.co/datasets/jesdga/basalt-quality-v2/tree/e14d1967ab5158458babf2b79c894667b6df20f5/qwen4-35b-a3b) supplied fixed conversations and BF16 scores. We fed each quantized target the same recorded continuation at every step. This is called **teacher forcing**. It compares next-token predictions without allowing an early change to alter every subsequent input.

| Target | Same first choice on code | Same first choice overall | Overall mean KL divergence |
|---|---:|---:|---:|
| UD-Q6_K | 58,552 / 59,558 | 196,084 / 205,459 | 0.0389 |
| GSQ-RCO IQ3_XXS | 57,200 / 59,558 | 185,132 / 205,459 | 0.1612 |

These [target-only measurements](../data/bf16-agreement.csv) favor Q6 on this sample. They cannot say how often the full speculative server will solve a coding task. A separate [vocabulary coverage test](../data/draft-coverage.csv) found BF16’s first-choice token in the 40,282-row draft list for 96.65% of code positions. The verifier retains the full target vocabulary even for proposals outside the list.

## Evidence still missing

- Repeated graded comparisons of RAM and on-demand Q6 across difficulties, with equal output budgets. Keep timeouts, parse failures and capped responses in the denominator.
- A matched full-precision generation baseline under the same protocol.
- Sustained runs with filled caches, multiple conversation edits and several independent GPU allocations.
- Separate quality tests for relaxed acceptance, smaller lookup tables and routing changes before recommending any of them.

[See the speed experiments](results.md) · [Inspect all data](../data/README.md)
