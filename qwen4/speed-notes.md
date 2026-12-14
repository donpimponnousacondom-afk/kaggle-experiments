# Qwen4 speed experiments on two T4s

These runs measure one active chat on its own pair of T4s. We used up to two private batch jobs and one private interactive job on separate pairs of T4s. Each worker tested one configuration at a time. All weights, the n-gram table and the GPU builds stay on Kaggle. The [data catalogue](data/README.md) lists the published measurements and their units.

[Experiment guide](README.md) · [Chart sources](scripts/) · [All timed generations](data/speed-steps.csv)

The linked HTML charts run offline. Download them and open the files locally. Names such as `q6-long` refer to historical test settings. The public notebook offers `q6-ram` and `q6`.

## What the tests establish

The [speed chart](speed.html) covers **902 timed generations** and **1,518,724 output tokens** on dual T4 workers, excluding warm-ups. The logs mark 848 generations usable before pairing. The last Q6 session finished all 121 planned trials including three warm-ups. Its saved outputs matched the three live logs.

| Question | Measured decode | Gain | Evidence |
|---|---:|---:|---|
| Fastest Q6 with matching text | 52.01 → 72.01 t/s | +38.4% | Direct RAM load, 6/6 output hashes identical |
| Fastest Q6 with reasoning and Python | 69.52 → 86.88 t/s | +25.0% | Relaxed sampling, 6/6 completed, 0/6 identical |
| Fastest Q6 on fresh reasoning prompts | 65.27 → 117.30 t/s | +79.7% | Four active experts, relaxed sampling, 4/4 completed, no Python checks |
| Repeated IQ3 with original BF16 lookup | 48.48 → 59.03 t/s | +21.8% | Same six prompts tested five times, 29/30 comparisons faster |

Each row has its own matched baseline. The percentages cannot be added or multiplied across rows. The Q6 tests above used short prompts and 57,344 allocated slots. The 114,688-slot direct RAM test had seven GPU memory failures in seven attempts.

The [earlier LiveCodeBench sample](data/coding-runs.csv) contains **120 graded solutions** to the same 20 problems across six settings. The original IQ3 DFlash2 setup passed 14/20 and the earlier tuned setup passed 12/20. Both had 49,152 output tokens per problem. [The five capped tuned problems](data/coding-retries.csv) used the same seeds with 98,304 output tokens on the second attempt. Two more passed, bringing that result to 14/20 under the larger budget.

The speed trials measured throughput, completion length, repetition and selected syntax checks on short prefixes. Output hashes detect differences between runs. The 902 prefixes were never graded as completed solutions. See the [separate quality checks](docs/quality.md) for what was tested after the speed campaign. The shorter measurements cannot establish coding accuracy or performance over a complete solution.

## Matched speed measurements

The **Two screening prompts** panel uses only settings that completed both selection inputs and passed the worker checks. It pools each setting's tokens and seconds over those two inputs. The primary ranking uses separate inputs in both test orders. A high screening rate alone is a reason to run the next test. It gives no accuracy estimate.

The [interactive chart](speed.html) separates the first question, used to explore settings, from the new prompts used to check the selected configuration. The [pair table](data/speed-pairs.csv) includes per-prompt decode and request times. The [pooled results](data/speed-confirmations.csv) count both run orders.

The [standard sampling table](data/speed-standard.csv) compares settings with unchanged target sampling on each prompt. It records both GPU clocks during decoding when available. In a three-way test, A is the baseline, C is the new standard profile and B is the relaxed profile. An early stop in B leaves the A/C comparison intact. In a two-way standard test, B is the candidate. These rows overlap the pair table and count only once toward the total number of measurements.

| Worker and selected change | Previous DFlash2 | Selected | Raw gain | Including prompt | Prompts |
|---|---:|---:|---:|---:|---:|
| Q6 RAM · 4 experts, relaxed d7, k 256 vs standard d3 | 65.27 t/s | 117.30 t/s | +79.7% | +76.9% | 4 |
| Q6 RAM · relaxed depth 5, top-8 guard vs RAM depth 3 | 65.99 t/s | 87.27 t/s | +32.2% | +30.2% | 4 |
| Q6 RAM · relaxed depth 7, k 256 vs RAM depth 3 | 65.99 t/s | 84.57 t/s | +28.1% | +26.5% | 4 |
| IQ3 · Q8_0 lookup in RAM, standard sampler | 44.78 t/s | 74.06 t/s | +65.4% | +65.7% | 4 |
| IQ3 · 4 experts, relaxed depth 7 | 45.24 t/s | 112.90 t/s | +149.5% | +148.9% | 4 |
| IQ3 · 8 experts, relaxed depth 7, guard 20 | 45.24 t/s | 94.33 t/s | +108.5% | +107.2% | 4 |
| IQ3 · IQ4_NL n-grams in RAM, relaxed | 44.32 t/s | 89.84 t/s | +102.7% | +105.3% | 2 |
| IQ3 · fixed IQ4_NL in RAM, relaxed reasoning | 43.61 t/s | 87.95 t/s | +101.7% | +100.9% | 4 |
| IQ3 · IQ4_NL already in RAM, relaxed depth 2 → 7 | 88.89 t/s | 96.65 t/s | +8.7% | +8.3% | 4 |
| IQ3 · pre-read IQ4_NL, standard sampler, reasoning | 44.78 t/s | 75.20 t/s | +67.9% | +68.6% | 4 |
| IQ3 · pre-read IQ4_NL, standard sampler, Python | 63.16 t/s | 87.36 t/s | +38.3% | +41.4% | 2 |
| IQ3 · standard depth 2, second run, reasoning | 43.61 t/s | 54.73 t/s | +25.5% | +22.9% | 4 |
| IQ3 · standard depth 2, second run, Python | 61.69 t/s | 70.70 t/s | +14.6% | +15.9% | 2 |
| IQ3 · BF16 n-grams, relaxed, depth 5 | 44.17 t/s | 78.80 t/s | +78.4% | +72.7% | 2 |
| IQ3 fixed depth 2 · standard, reasoning | 42.50 t/s | 52.26 t/s | +22.9% | +18.0% | 4 |
| IQ3 fixed depth 2 · standard, Python | 62.57 t/s | 67.90 t/s | +8.5% | +8.4% | 2 |
| IQ3 fixed depth 2 · relaxed, reasoning | 42.50 t/s | 61.23 t/s | +44.1% | +33.3% | 4 |
| IQ3 sampler sweep · relaxed | 41.29 t/s | 64.23 t/s | +55.6% | +53.6% | 2 |
| Q6 sampler sweep · relaxed | 49.64 t/s | 49.52 t/s | −0.2% | −0.1% | 2 |
| Q6 · 4 experts, relaxed, depth 7 | 49.32 t/s | 70.94 t/s | +43.8% | +39.7% | 2 |
| Q6 · Q8_0 lookup in RAM, standard reasoning | 49.40 t/s | 70.06 t/s | +41.8% | +43.9% | 4 |
| Q6 · Q8_0 lookup in RAM, standard Python | 57.88 t/s | 76.06 t/s | +31.4% | +34.4% | 2 |
| Q6 on demand · depth 2, standard reasoning | 42.98 t/s | 48.25 t/s | +12.3% | +7.2% | 4 |
| Q6 on demand · depth 2, standard Python | 59.33 t/s | 57.81 t/s | −2.6% | −2.7% | 2 |
| Q6 on demand · depth 5, relaxed reasoning | 42.98 t/s | 60.00 t/s | +39.6% | +31.7% | 4 |
| Q6 · Q8 in RAM, standard depth 2, Python | 55.67 t/s | 72.82 t/s | +30.8% | +33.4% | 2 |
| Q6 · Q8 in RAM, relaxed depth 5, Python | 55.67 t/s | 93.95 t/s | +68.8% | +69.5% | 2 |
| Q6 table pre-read · standard, reasoning | 50.17 t/s | 53.17 t/s | +6.0% | +4.0% | 3 |
| Q6 table pre-read · standard, Python | 60.03 t/s | 62.51 t/s | +4.1% | +4.8% | 2 |

The first IQ3 experiment timed 53 outputs after warm-up. It selected a Q4 draft on GPU 1, the alternate runtime, depth 2, draft temperature multiplier 0.45, acceptance factor 0.055 and a 20% confidence cutoff. It kept the model’s eight active experts and the 114,688-token context allocation. The sampler changes the probability of possible answers. No coding grades were collected.

The two matched prompts ran at 39.05 → 70.87 and 43.79 → 58.73 tokens/s. This saved 8.6 seconds per 1,000 output tokens overall. **The size of the gain is uncertain.** The two GPUs’ end-of-run clock readings averaged 1,099 MHz on the baseline and 1,380 MHz on the candidate. A single clock reading cannot separate the effects of hardware and configuration. Later workers use up to 1,280 untimed warm-up tokens after a fresh start and on confirmation runs. They also collect clock and power samples throughout generation.

The first Q6 experiment timed 52 outputs. It retained the Q4 draft on GPU 0 and the original runtime, increased depth from 3 to 5 and used a draft multiplier of 0.20, acceptance factor of 0.055 and a 20% confidence cutoff. It kept the 57,344-token allocation. The held-out rates were 48.69 → 48.72 and 50.63 → 50.34 t/s. Its 45.5% selection gain disappeared on the next two prompts. All four IQ3 and Q6 pairs produced different text across settings. Neither comparison establishes a quality improvement.

## Combined speed on reasoning and Python

Select **4 reasoning + 2 Python** in the [chart](speed.html) to include only runs with four complete reasoning pairs and two complete Python pairs. Both test orders must be present in each category. The speed is total output tokens divided by total time, so slower responses get their full time cost. The two workers used different sets of reasoning prompts. Compare within each row.

| Standard sampling | Tokens per setting | Decode t/s | Change | With prompt t/s | Change | Identical outputs |
|---|---:|---:|---:|---:|---:|---:|
| IQ3 · BF16 table · Q4 draft on GPU 1, depth 2 | 9,728 | 47.29 → 56.36 | +19.2% | 45.71 → 52.82 | +15.6% | 0/6 |
| IQ3 · same standard settings, second worker | 10,752 | 47.60 → 58.51 | +22.9% | 45.17 → 54.80 | +21.3% | 0/6 |
| Q6 · Q8 table in RAM · Q4 draft on GPU 0, depth 3 | 8,960 | 52.01 → 72.01 | +38.4% | 48.68 → 68.60 | +40.9% | 6/6 |
| Q6 · Q8 on demand · Q4 draft on GPU 0, depth 2 | 9,728 | 47.08 → 50.91 | +8.1% | 44.77 → 46.82 | +4.6% | 0/6 |

Identical means the complete output hashes matched for those specific prompts and seeds. With a different draft, the sampler may consume random draws in a different order. Neither a match nor a difference establishes benchmark accuracy.

### Five runs of the standard IQ3 profile

The [five repeats](speed.html#replication) used the same six prompts, seeds, runtime builds and settings. Each run generated 1,664, 1,920 or 2,048 tokens per reasoning prompt and 1,536 per Python prompt, matching lengths within every pair. Each setting produced 51,200 tokens. These are five observations each of six prompts. Three of the five runs shared a Kaggle session.

| IQ3 · original BF16 table | Faster pairs | Decode t/s | Change | Including prompt t/s | Change |
|---|---:|---:|---:|---:|---:|
| Reasoning | 20/20 | 44.19 → 55.11 | +24.7% | 41.95 → 51.07 | +21.7% |
| Python | 9/10 | 62.66 → 70.77 | +13.0% | 60.10 → 68.32 | +13.7% |
| Combined | 29/30 | 48.48 → 59.03 | **+21.8%** | 46.13 → 55.25 | **+19.8%** |

The five pooled decode gains ranged from +19.2% to +23.4%. With prompt processing, 28 of 30 pairs were faster. The prompts that ran the original setup first gained 35.3% in decode, versus 11.1% on the other prompts. Each prompt kept the same order in every run, so workload and order effects cannot be separated. Mean GPU clocks rose from 1,286 to 1,313 MHz. Output hashes matched on repeats within a setting at the same length. Switching drafts changed the text on all 30 pairs.

### IQ3 with standard sampling and a smaller n-gram table

The third IQ3 run included both settings above and one new option. It kept the depth-2 draft on GPU 1 and changed the n-gram table from BF16 on demand to IQ4_NL with a sequential pre-read. All three used eight active experts, F16 KV, 114,688 slots and the same target sampling parameters. The table change affects the target model's numerical outputs. There were no identical outputs between the original and the final setting on these six prefixes.

| 9,728 tokens per setting | BF16, depth 3 | BF16, depth 2 | IQ4_NL, depth 2 | Total change |
|---|---:|---:|---:|---:|
| Reasoning, 4 prompts | 44.78 | 55.21 | 75.20 | +67.9% |
| Direct Python, 2 prompts | 63.16 | 71.77 | 87.36 | +38.3% |
| Pooled decode t/s | 49.31 | 59.55 | **78.66** | **+59.5%** |
| With prompt and streaming | 46.54 | 55.47 | **74.98** | **+61.1%** |
| Mean GPU clock in MHz | 1,296 | 1,322 | 1,360 | +4.9% |

Both orders were measured for both tasks. The first step gained **20.8%** in decode. With depth 2 held fixed, the smaller table plus pre-read gained a further **32.1%**, or **35.2%** with prompt processing. The two percentages compound. This run measures those two table changes together. The earlier table sweep separates them.

Pre-reading and hashing the 11.52 GB table took **40.22 seconds** and raised file residency from 22.1% to 100%. The server recorded zero disk reads during all six outputs. Against BF16 at depth 2, the six requests saved 45.63 seconds. At that mix of prompts and speeds, around 8,576 output tokens cover the extra pre-read time. This estimate excludes model staging and other startup costs. The two Python prefixes each contained seven parseable functions. This checks syntax only.

### IQ3 with the Q8 n-gram table in RAM

The Q8 test paired the IQ3 target with the second shard of the Q6 model. The shard matched its 21,760,487,616-byte pin. It took 309.2 seconds to stage and 157.0 seconds to load. The server used 23.51 GB of resident memory with no swap.

Both experiments used the same depth-2 draft on GPU 1, all eight experts, the original sampler and four reasoning prompts of 1,664 output tokens each. The four BF16 controls matched byte for byte between the two experiments.

| Lookup and loading method | BF16 t/s | Smaller table t/s | Change | With prompt | Python checks |
|---|---:|---:|---:|---:|---:|
| Q8_0 · direct load | 56.26 | 74.06 | +31.6% | 51.90 → 69.81 | 1/2 |
| IQ4_NL · pre-read | 55.21 | 75.20 | +36.2% | 50.81 → 70.99 | 2/2 |

The 1.5% gap between the smaller tables is comparable to the 1.9% variation between BF16 controls. These were separate runs and the two loading methods also differed. Each percentage in the table compares the two settings on its own worker.

Including the draft and placement changes, the four reasoning prefixes went from 44.78 to 74.06 t/s (+65.4%). Across those pairs the server averaged 100 MiB of reads during each output before the changes and zero afterward. Mean GPU clocks rose from 1,262 to 1,377 MHz.

The Q8 Python prefixes reached 86.61 and 84.05 t/s. The parser counted eight complete functions in the first and zero in the second. The latter was excluded, so there is no six-prompt pooled result or launcher preset for this combination. A prefix can end inside a function. These checks do not determine whether the completed program would pass.

### Repeating the fastest IQ3 reasoning setup

The choice run repeated the depth sweep winner on a second pair of T4s. Both used eight active experts, IQ4_NL in RAM, depth 7, top k 64, p 1, draft ×0.22, α 0.02 and guard 20. Both generated exactly 2,048 tokens per prompt.

| Same prompts and seeds | First t/s | Repeat t/s | Change |
|---|---:|---:|---:|
| arc191_c | 104.88 | 99.93 | −4.7% |
| abc396_g | 95.47 | 91.84 | −3.8% |
| arc196_d | 97.61 | 97.15 | −0.5% |
| abc391_d | 89.82 | 89.15 | −0.7% |
| Pooled | 96.65 | 94.33 | −2.4% |

Across both runs, 16,384 tokens took **95.47 t/s** to decode or **90.15 t/s** including the prompts. The logged settings, launch arguments after path substitution, sampler library hash, prompt hashes, seeds, token limits and warm-up lengths matched. **None of the four text hashes matched across runs.** These results show similar speed on the same four inputs. They do not establish deterministic output or equivalent accuracy.

The additional Python checks at the same sampler settings yielded 110.29 and 103.98 t/s. The second showed **22.67% repeated windows**, above the 15% limit. It is excluded from paired speed comparisons. This is why the 8-expert relaxed profile remains experimental.

### Four or eight active experts

The same six prompts were run on the choice worker. All four reasoning inputs had 2,048 output tokens per setting. The two Python prefixes had 1,536 each. All runs used the same target context allocation of 114,688 slots. Each setup used the same prompts, limits and seeds.

| Setup | Reasoning t/s | With prompt | Mean MHz | Python checks |
|---|---:|---:|---:|---:|
| BF16 n-grams, depth 3, 8 experts | 45.24 | 43.02 | 1,268 | 2/2 |
| BF16 n-grams, depth 2, 8 experts | 56.99 | 53.17 | 1,314 | 2/2 |
| IQ4_NL in RAM, depth 7, 8 experts, guard 20 | 94.33 | 89.13 | 1,326 | 1/2 |
| IQ4_NL in RAM, depth 7, 4 experts, no guard | **112.90** | **107.06** | 1,381 | 1/2 |

These are paired measurements. The original DFlash2 configuration ran before each alternative on two reasoning prompts and after each on the other two. The last row was **149.5% faster** in decode and **148.9% faster** with prompt processing. It changes the target's active experts, n-gram values and sampler. None of its four texts matched the baseline. The clock difference also favors the last row.

The last row gained 19.7% over the guarded row, with the 8-expert run first on every input. Both the guard and draft multiplier changed as well as expert count. A single separate screen held everything except expert count fixed. Moving from eight to four increased 93.79 to 110.19 t/s without a guard and 99.22 to 110.42 t/s with guard 20. Raising top k from 64 to 128 reached 125.76 t/s on that one prompt. Top k 256 failed the syntax check.

In direct Python, the 4-expert path hit 137.21 t/s over just 11.2 seconds with 14.86% repeated windows on one module. The other triggered the text health check despite 11 parseable definitions. Neither relaxed setup has a valid six-prompt pooled speed here. **Use the 112.90 t/s number only for this reasoning experiment.**

## IQ3 direct Python speed

The direct code sweep held the IQ4_NL lookup in RAM and used all eight experts. With reasoning off, it measured 1,920-token prefixes per prompt. It checked the syntax of preceding definitions if the final definition was cut short. The code was never executed.

| Selection on two Python prompts | Decode t/s | Change from standard d2 |
|---|---:|---:|
| Standard d2 | 88.98 | — |
| Standard d4 | 95.93 | +7.8% |
| Relaxed d7, guard 3, k 20 | 105.13 | +18.1% |
| Relaxed d5, guard 8, k 64 | 110.92 | +24.7% |

Two **new** Python prompts confirmed a speed gain for d5, guard 8, k 64, p 1, draft ×0.45, α 0.02. Decode rose from **87.98 to 109.08 t/s (+24.0%)** and throughput including prompt time from **86.33 to 106.57 (+23.4%)**. Both settings generated 3,840 tokens over the two requests. Clocks averaged 1,349 vs 1,310 MHz. The baseline ran first on one prompt and second on the other.

The two outputs took 44.48 vs 36.03 seconds. Parseable top-level function definitions fell from 24 to 19. That gives **32.37 vs 31.64 definitions per minute (−2.3%)**. Repeated 10-piece windows rose from 3.17% to 7.67% on paths and from 5.88% to 10.03% on readings. Definition lengths can differ and the counts do not verify names, behavior or completeness. The higher rate is a token speed result only.

## Q6 with the original lookup in RAM

The direct load test kept the UD-Q6_K weights, Q8_0 n-gram table, all eight active experts, depth-3 Q4 draft on GPU 0, target sampler and 57,344-token allocation fixed. The only change was from `--load-mode mmap --lazy-mode on` to `--load-mode none --lazy-mode off`. Both variants kept `per_layer_token_embd` on CPU. The four reasoning prompts ran for 1,472 tokens each and the two direct Python prefixes for 1,536 each. Each prompt appeared once per setting, half starting on demand and half starting in RAM.

All six matched output digests were identical. Across 8,960 output tokens per setting the decode time fell from 172.26 s to 124.42 s, or **52.01 → 72.01 tokens/s (+38.4%)**. Including prompt processing and streaming, request time fell from 184.06 s to 130.62 s, or **48.68 → 68.60 tokens/s (+40.9%)**. Both Python prefixes were parseable under both settings. No tests were executed against generated code. These are short fixed-length outputs and do not establish benchmark parity.

The server read an average of 73 MiB during each reasoning output on demand and zero with the direct load. Clock averages moved from 1,158 to 1,401 MHz. GPU clocks also rose from 1,275 to 1,404 MHz on Python. The speedup includes this change in clocks. On the RAM run the server used 22.88 GB of resident memory with no swap, for a 21.76 GB table. The model took 215.8 s to load, against 266.1 s on the first on-demand launch and 124.1 s on the second. These launch times are excluded from both rates, and cold starts can change which option wins a single request.

The RAM setting was faster on all six pairs. Individual gains ranged from **26.1% to 52.6%**. The three pairs that started on demand gained **37.7%** pooled. The other three started in RAM and gained **39.2%**. Each order used different prompts, so these results combine prompt and run-order effects.

### Repeating the same Q6 control

Across the [timing records](data/speed-steps.csv), 30 of 34 timed standard depth-3 Q6 RAM responses at 57,344 slots reached the requested length. The other 4 returned an early stop during the first sweep. The count excludes warm-ups and covers recorded generation attempts only.

For a separate stability check, each row below groups runs with the same model, library and plugin hashes, full settings, prompt hash, seed and output budget. Each run repeated its first control at the end. The two 1,920-token reasoning pairs came from separate sweeps. The spread divides the fastest rate by the slowest rate and subtracts one.

| Input | Tokens | Decode t/s in test order | Spread | Match to first output |
|---|---:|---|---:|---:|
| abc394_e | 1,920 | 64.24 → 64.07 → 64.17 → 64.44 | 0.57% | 4/4 |
| module-intervals | 1,920 | 78.66 → 79.64 | 1.24% | 2/2 |
| abc394_e | 2,304 | 66.17 → 65.87 | 0.46% | 2/2 |

Matching hashes describe repeatability on these inputs. The timing checks did not test correctness or long-running server uptime.

### Q6 with 114,688 slots and Q8 KV

The larger Q6 allocation hit CUDA memory errors with direct host loading. The short reasoning prompts used only a small fraction of the allocated context. These failures limit which settings we can combine on two T4s. The 57,344-slot F16 result above does not establish a speedup at 114,688. The earlier on-demand retrieval at 100,045 input tokens used a different launch and workload.

The direct load finished **7/7 times**, averaging **218.9 seconds** with zero server swap recorded. All seven then reported CUDA out of memory before the timed output. That leaves **0 matched pairs**. These attempts include one initial run and six comparisons. The short-test launcher also used `--no-warmup`. For the measured speed profile use `q6-ram` at 57,344. The earlier 114,688-slot test used a separate on-demand configuration called `q6-long`.

The on-demand control at this capacity also proved unreliable. Four of eight timed attempts returned usable output. The other four lost the connection or lacked a token count. The logs do not establish the cause of those four failures.

### Q6 repeat on longer reasoning prefixes

The Q6 follow-up kept the original weights, all eight experts, the Q8 n-gram table in RAM, the Q4 draft on GPU 0 and 57,344 slots of F16 KV. All settings ran on the same pair of T4s. The server took 299.2 seconds to load and used 23.50 GB of resident memory with no swap.

Each setting processed the same four prompts for 1,920 output tokens apiece. Both test orders were represented. These were fresh prompts for the Q6 sweep. The tests used them previously for IQ3. Timings exclude loading.

| Draft and sampling | Decode t/s | Gain | With prompt t/s | Gain | Peak repetition |
|---|---:|---:|---:|---:|---:|
| 3 · standard | 65.99 | — | 62.71 | — | 0.52% |
| 2 · standard | 68.57 | +3.9% | 65.05 | +3.7% | 1.09% |
| 7 · relaxed · k 256 | 84.57 | +28.1% | 79.31 | +26.5% | 1.90% |
| 5 · relaxed · k 64 · top-8 guard | **87.27** | **+32.2%** | **81.67** | **+30.2%** | 2.02% |

The guarded setting gained 30.2–33.7% in decode on individual prompts. It beat depth 7 on two of four and finished 3.2% ahead in aggregate. The two relaxed settings both use a draft temperature multiplier of 0.45, an acceptance coefficient of 0.02 and top-p of 1. The guard limits where relaxed acceptance applies. Both settings change the sampling distribution. The gain cannot be attributed to depth alone, and these responses have no coding grade.

### Q6 with six matched outputs

The depth-7 setting completed all six fixed-length prompts in the same RAM session. The depth-5 setting above ran only the reasoning prompts in this comparison. It has no six-output total here. The separate standard control at session start and finish produced identical text at 64.17 and 64.44 t/s, a 0.4% difference.

| 10,752 tokens per setting | Standard d3 | Standard d2 | Relaxed d7 | d7 vs d3 |
|---|---:|---:|---:|---:|
| 4 reasoning prompts | 65.99 | 68.57 | 84.57 | +28.1% |
| 2 Python prompts | 80.26 | 77.28 | 93.25 | +16.2% |
| Decode t/s | 69.52 | 70.85 | **86.88** | **+25.0%** |
| With prompt and streaming | 66.34 | 67.56 | **82.03** | **+23.6%** |
| Mean GPU clock in MHz | 1,312 | 1,399 | 1,204 | |

Depth 7 beat depth 3 on all six inputs. It changed all six outputs. The two 1,536-token Python prefixes contained 16 complete functions in total, versus 12 for standard depth 3. Peak repetition went from 5.34% to 9.43% on those prefixes. The checker parsed syntax locally without executing model code. None of these solutions was graded.

For comparison, the IQ3 run named `locked-iq3` used the same six input hashes, seeds and token limits. Standard depth 2 reached 58.51 t/s with IQ3 and 70.85 t/s with Q6, a 21.1% advantage for that Q6 configuration. The setups differ in runtime, draft placement, table precision, RAM loading and allocated context. This comparison cannot isolate weight precision. The relaxed IQ3 setup failed a Python check, so a six-input comparison of the relaxed settings is unavailable.

### Q6 Python-only sweep

The second stage of the same Q6 session reused both verified shards. The direct load took 216.6 seconds with no swap. All timed outputs used 1,920 tokens, reasoning disabled, 57,344 slots, F16 KV and eight experts. The first and last depth-3 controls matched exactly at 78.66 and 79.64 t/s.

On the first Python prompt with standard sampling, depths 2, 3, 4, 5 and 7 reached **77.16, 78.66, 89.44, 89.45 and 82.60 t/s**. The highest two were within 0.02 t/s. Depth 4 produced five parseable functions compared with nine at depth 5.

| Two screening prompts | Pooled decode t/s | Change vs standard d3 |
|---|---:|---:|
| Standard d3 | 79.98 | — |
| Standard d5 | 84.02 | +5.1% |
| Relaxed d5 · coefficient 0.18 | 88.27 | +10.4% |
| Relaxed d5 · guard 3 · k 20 | 93.97 | +17.5% |
| Relaxed d5 · guard 3 · k 64 | 99.22 | +24.1% |

The fastest setting repeated up to 13.20% of text windows on the screening prompts. The two fresh prompts reversed test order. On `module-paths`, speed rose from 82.13 to 98.55 t/s, with 11 and 12 parseable functions. On `module-readings`, the standard output contained 10 parseable functions at 85.27 t/s. The faster setting reached 98.71 t/s but the parser found zero complete functions in 6,324 characters. That output was excluded. There is no pooled gain for the fresh prompts. This result is for the top-3 guard, distinct from the top-8 guard in the reasoning experiment.

### Q6 with two 2,304-token screening prompts

The final stage of the same session reused both staged shards. The two screening inputs were `abc394_e` and `3717`. All settings below used the original Q6 weights, eight active experts and the 21.76 GB Q8 table in RAM. The relaxed settings used a 0.45 draft temperature multiplier, coefficient 0.02 and top-p 1.

| Sampling | Decode t/s | Change | With prompt t/s | Peak repetition |
|---|---:|---:|---:|---:|
| Standard depth 3 | 67.24 | — | 64.31 | 5.75% |
| Depth 5 · top-8 guard · k 64 | 87.51 | +30.1% | 82.99 | 5.72% |
| Depth 7 · k 32 | 86.36 | +28.4% | 81.95 | 7.54% |
| Depth 7 · k 128 | **94.03** | **+39.8%** | **88.81** | 6.59% |
| Depth 7 · k 256 | 83.36 | +24.0% | 79.26 | 3.30% |

With the same profiles, library hashes, prompts and seeds within each pair, the top-8 guard improved all four earlier reasoning pairs and both screening pairs. Across those six reasoning inputs, 12,288 tokens per setting, the change was **66.46 → 87.36 t/s (+31.5%)** in decode and **63.30 → 82.16 (+29.8%)** including prompt time. This includes two selection inputs. The six-prompt result for `q6-relaxed` used two direct Python prefixes instead. Each result needs its own baseline.

### Q6 and lower-precision experts

The repack converted 88 Q6_K and 32 Q5_K routed expert matrices to Q4_0 across 40 layers. The first shard shrank from 29.19 to 22.02 GB. Combining the 18.13 GB saved payload with the unchanged spans took 167.35 seconds on the worker. The second shard stayed at 21.76 GB. Reducing the number of active experts from eight to four is a separate change to the model. The [screening charts](speed.html#repacked-q6/twoScreen) hold sampler width fixed within each comparison.

With the original routed weights and top-k 256, the same screening inputs measured **67.24 → 83.36 → 128.63 t/s**. The first step changed the draft and sampler. The second reduced eight active experts to four, a further **54.3%** gain. Draft acceptance rose from 58.6% to 73.8% in that second step. Total request throughput rose from 64.31 to 120.05 t/s across both changes. Both four-expert responses passed the repetition check, with 5.87% and 0.74% repeated windows.

At four active experts, top-k 32 failed the first prompt with 27.42% repetition. Top-k 128 failed the second with 22.16%. At depth 6, 132.04 t/s on one prompt came with 41.78% repetition and was excluded. At depth 7, increasing the draft temperature multiplier to 0.60 at k 128 allowed both screening prompts to pass at 114.38 t/s. These settings change the model's computation and the sampling distribution. Passing a repetition check cannot establish answer accuracy.

At four active experts the Q4 repack reduced combined GPU allocation from 28,968 to 22,136 MiB, saving **6.67 GiB** at the same context and cache settings. All three unguarded widths failed at least one of the two prompts. At k 256 the two raw timings pooled to 144.44 t/s, but 39.04% of text windows repeated on the second prompt. The k 128 top-8 guard passed both at 120.49 t/s, with peak repetition of 13.78%. The fastest accepted two-prompt rate at four active experts remained 128.63 t/s with the original Q6 model.

With eight active experts all six combinations passed both screening prompts. The same Q4 repack helped at two sampler widths and slowed the third. The best setting for each precision used a different width. All rows used relaxed sampling, depth 7, a 0.45 draft temperature multiplier and no rank guard.

| Top-k | Q6 decode t/s | Q4 decode t/s | Change | Q6 → Q4 with prompt, t/s | Peak repetition Q6 → Q4 |
|---:|---:|---:|---:|---:|---:|
| 32 | 86.36 | 98.44 | +14.0% | 81.95 → 93.22 | 7.54% → 6.49% |
| 128 | 94.03 | 92.26 | −1.9% | 88.81 → 87.64 | 6.59% → 2.27% |
| 256 | 83.36 | 94.42 | +13.3% | 79.26 → 89.58 | 3.30% → 2.38% |

Across both expert counts, 7/12 settings passed both prompts. Only one of six width and precision combinations allowed a direct comparison of four and eight active experts without a failed screen. The Q4 weights also ran at higher GPU clocks on all three eight-expert comparisons, so these numbers include differences in operating conditions.

At depth 3 with standard sampling and eight experts, switching only the routed weights to Q4 raised decode throughput from **67.24 to 72.26 t/s (+7.5%)** on the two screening prompts. Including prompt processing, throughput rose from 64.31 to 69.10 t/s. These are measurements of a different quantization, with no accuracy score.

The Q4 guard sweep tested depths 2 through 7 on the first input, 2,304 tokens per setting. At depth 5, a top-20 guard with draft multiplier 0.22 reached 106.98 t/s versus 96.73 with a top-8 guard and multiplier 0.45. At depth 7 the order reversed, 93.73 versus 101.02 t/s. These tests changed the guard and draft temperature together. They cannot isolate the effect of either one.

The second screening prompt narrowed the gap between the two depth-5 guards. These rates pool 4,608 generated tokens per setting. Changes are relative to the preceding row. The first step changes several sampling and draft settings together, and the last changes both guard size and draft temperature.

| Eight active experts | Decode t/s | Step | With prompt t/s | Peak repetition |
|---|---:|---:|---:|---:|
| Q6 · standard d3 | 67.24 | — | 64.31 | 5.75% |
| Q6 · relaxed d5, top-8 guard, ×0.45 | 87.51 | +30.1% | 82.99 | 5.72% |
| Q4 · relaxed d5, top-8 guard, ×0.45 | 98.35 | +12.4% | 93.18 | 4.77% |
| Q4 · relaxed d5, top-20 guard, ×0.22 | 105.17 | +6.9% | 99.26 | 5.71% |

With Q4 and standard sampling, reducing depth from 3 to 2 was slightly slower, 72.26 → 71.54 t/s. Among the 15 settings that passed the second screen, the worker selected the original Q6 weights with four active experts, depth 7 and top-k 256 for the separate prompt check.

### Four fresh Q6 reasoning prompts

The [selected configuration](speed.html#repacked-q6/verdict) generated 9,216 tokens on four held-out inputs at **117.30 t/s**. Throughput including prompt processing and streaming was **110.39 t/s**. The first two inputs used for selection had pooled to 128.63 t/s. None of those screening tokens count toward this comparison.

All four 2,304-token outputs finished and passed the short checks. Repetition ranged from 0.45% to 2.56%. The worker used four active experts instead of eight, draft depth 7 instead of 3, top-k 256, top-p 1, a 0.45 draft multiplier and relaxed acceptance with coefficient 0.02. The two configurations used the same original Q6 weights, Q8 table in RAM, 57,344 slots and F16 KV. This experiment measured no direct Python prompts or graded solutions.

| Fresh input | First setting | Standard 8 t/s | Relaxed 4 t/s | Repetition, 4 active | Decode change |
|---|---|---:|---:|---:|---:|
| arc191_c | Standard 8 | 68.07 | 127.98 | 2.25% | +88.0% |
| abc396_g | Standard 8 | 66.48 | 108.81 | 0.45% | +63.7% |
| arc196_d | Relaxed 4 | 63.71 | 113.73 | 2.14% | +78.5% |
| abc391_d | Relaxed 4 | 63.08 | 120.44 | 2.56% | +90.9% |

All four comparisons were faster, with **65.27 → 117.30 t/s (+79.7%)** for decode and **62.39 → 110.39 t/s (+76.9%)** including prompt processing and streaming. Baseline-first pairs gained 74.9%, candidate-first pairs 84.5%. Each order used different inputs. Average GPU clocks during generation were 1,300 → 1,288 MHz. All four outputs differed. The model and sampler changed together, so the individual contributions to this gain remain uncertain.

## Q6 with on-demand reads and a fixed draft depth

The fixed Q6 run kept the original Q6 weights, 8 active experts, Q8 lookup, Q4 draft on GPU 0 and 57,344-token allocation. The four reasoning prompts ran for 1,664 tokens each. Two began with the previous depth-3 setting and two ended with it. Both alternatives were faster on all four prompts. The depth-2 run kept standard sampling. Depth 5 used a draft temperature multiplier of 0.45, acceptance factor 0.02 and top-8 guard with k = 64 and p = 1. It gained 24.4% over depth 2. Mean clocks were 1,093, 1,203 and 1,133 MHz at depths 3, 2 and 5 respectively.

| Direct Python · 1,536 tokens | Previous depth 3 | Standard depth 2 | Relaxed depth 5 |
|---|---:|---:|---:|
| Intervals | 60.02 t/s | 60.24 t/s | 71.66 t/s · excluded |
| Tables | 58.66 t/s | 55.58 t/s | 74.99 t/s · excluded |

Both relaxed Python samples hit the length limit. The prefix parser found zero complete top-level functions on intervals. On tables it found seven, but the output triggered the worker’s text check. That check can also flag repeated separators. Neither exclusion proves the full answer would be incorrect. The smaller clamp syntax checks passed on both. We left this depth-5 setting out of the launcher. The standard runs passed both Python checks, and their combined results appear above. Adding the RAM gain from a different worker to the depth gain would overstate what we measured.

## Q6 with RAM loading and a different sampler

The combined Q6 test ran two Python module requests with reasoning off. Each setting produced 1,536 tokens per request. The test ran the three configurations in order on one request and in reverse order on the other. All six prefixes contained parseable functions. We did not run the generated code. The comparison uses the original Q6 weights, Q8 n-grams, eight active experts and the 57,344-token allocation throughout.

| Change | Intervals t/s | Tables t/s | Pooled t/s | Step | With prompt t/s |
|---|---:|---:|---:|---:|---:|
| On demand, standard depth 3 | 55.53 | 55.81 | 55.67 | — | 52.90 |
| RAM, standard depth 2 | 72.01 | 73.65 | 72.82 | +30.8% | 70.55 |
| RAM, relaxed depth 5 | 90.73 | 97.40 | 93.95 | +29.0% | 89.68 |

This amounts to **+68.8% decode and +69.5% including the prompt** from the first row to the last. The last row used a draft temperature multiplier of 0.45, acceptance factor 0.02, guard 8, top-k 64 and top-p 1. The steps each change more than one setting. The measured gain includes a move from 66 MiB to zero disk reads per output and mean clock rates of 1,264, 1,462 and 1,327 MHz respectively.

These are short Python prefixes. Zero of the two final outputs matched the first setting exactly. Compared with the earlier on-demand test on another worker, both depth-3 controls and both standard depth-2 outputs reproduced their respective hashes. Neither relaxed output did. The earlier relaxed configuration failed both quick checks. Both new ones passed, with 1.96% and 4.95% repeated windows. The differences do not establish that loading the table into RAM improves correctness. The four short contest questions all finished too early for a matched timing comparison. The [timing prompt notes](#choosing-output-lengths) describe the correction.

### Q6 depth and sampler width with the Q8 table in RAM

The next stage of the same worker used one warm server, all eight experts and 1,920 output tokens per setting. It kept the 57,344-token allocation and F16 cache. The reference already held the full table in RAM. Its first and last control runs on `abc394_e` returned the same output at 64.24 and 64.07 tokens/s. This stage measures the effect of the remaining settings after the RAM change.

| Selection settings | abc394_e | 3717 | Pooled t/s | With prompt | Repeats on 3717 |
|---|---:|---:|---:|---:|---:|
| Standard depth 3 | 64.24 | 67.79 | 65.97 | 62.86 | 5.12% |
| Standard depth 2, draft temperature ×1.15 | 67.29 | 66.67 | 66.98 | 63.72 | 1.74% |
| Depth 4, k 20, α 0.055 | 85.45 | 82.13 | 83.76 | 78.78 | 1.74% |
| Depth 4, k 64, guard 8 | 91.91 | 94.04 | 92.97 | 86.87 | 2.50% |
| Depth 5, k 64, guard 20, draft ×0.22 | 93.68 | 88.30 | 90.91 | 85.09 | 0.15% |
| Depth 5, k 64, guard 20, draft ×0.60 | 95.20 | 86.14 | 90.44 | 84.68 | 0.49% |
| Depth 7, k 64 | 83.35 | 85.04 | 84.19 | 79.14 | 0.15% |
| Depth 7, k 128 | 86.96 | 98.20 | 92.24 | 86.30 | 13.23% |
| Depth 7, k 256 | 93.25 | 95.70 | **94.46** | **88.20** | 5.65% |

These are selection prompts. The strongest setting gained 43.2% in decode and 40.3% including the prompt on them. All rows after the first two change the target distribution. Unless indicated otherwise, they used α 0.02 and draft temperature ×0.45. Rows at k 64 and above also used top-p 1. The fastest single run had the highest repetition rate on the second prompt.

At depth 7, moving from k 64 to 256 added 12.2% across both prompts. With guard 20 at depth 5, moving the draft multiplier from 0.22 to 0.60 gained 1.6% on the first prompt but lost 0.5% across both. The four short follow-up questions also used by the earlier stage were too short for timing. The next comparison uses the selected depth-7 configuration on longer prompts.

## IQ3 with IQ4_NL n-grams and relaxed sampling

The fastest paired result in the lookup study was **89.84 tokens/s** on one chat. Including prompt processing and streaming, the rate rose from **41.41 to 85.01 output tokens/s**. Both settings generated 1,664 tokens per prompt, or 3,328 tokens per arm. Prompt caching was off. The two questions were held out of this worker’s selection step. They also appear in earlier studies.

| Question and order | Previous | Selected | Decode gain | Including prompt | Mean GPU clocks |
|---|---:|---:|---:|---:|---:|
| 3722 · previous first | 43.58 | 89.20 | +104.7% | +103.1% | 1,169 → 1,329 MHz |
| abc390_f · selected first | 45.09 | 90.49 | +100.7% | +107.5% | 1,180 → 1,345 MHz |

The selected setup kept the GSQ-RCO IQ3 main weights, 8 of 8 active experts, F16 KV, a 114,688-token context allocation and temperature 1, top-k 20, top-p 0.95. It used the T4 fork, a Q4 draft on GPU 1 at depth 2, the 11.52 GB IQ4_NL n-gram table fully loaded into host RAM, draft temperature ×0.45 and relaxed acceptance 0.055. Draft acceptance rose from 57.2% and 59.9% to 89.2% and 88.7%. The server read about 95 MiB per previous run and 0 MiB on the selected runs. The faster clocks make it hard to separate the effect of any individual change.

Each selected decode took about 18.5 seconds. The paired comparison saved 11.43 seconds per 1,000 output tokens, excluding model setup. Both configurations passed the short sanity check. Neither response was identical to its control. A smaller n-gram table changes model weights, and relaxed acceptance changes sampling. These speed results leave coding quality unresolved.

### Four-prompt IQ3 follow-up

The fixed IQ3 comparison used a static sampler build and 1,920 tokens per reasoning prompt. The original DFlash2 configuration reached 43.61 tokens/s. The `iq3-standard` profile reached 54.73 (+25.5%). Replacing the BF16 table with IQ4_NL in RAM and changing the sampler raised that to **87.95 tokens/s**, another 60.7%. Overall, it gained **101.7%** in decode and **100.9%** including the prompt, from 41.33 to 83.04. Each setting produced 7,680 tokens. The final configuration won all four pairs, by 69.6% to 136.6%. All four output hashes changed.

| Contest prompt | Original | Standard | RAM + relaxed | Repeated windows in final output |
|---|---:|---:|---:|---:|
| arc191_c | 45.67 | 62.57 | 90.57 | 2.05% |
| abc396_g | 43.14 | 63.93 | 87.04 | 1.97% |
| arc196_d | 51.58 | 53.95 | 87.48 | 0% |
| abc391_d | 36.70 | 43.63 | 86.84 | 0% |

The direct load took 90 seconds, with a verified 11.52 GB lookup and no swap. Mean server reads dropped from 113 MiB per output to zero. Mean T4 clocks rose from 1,233 to 1,371 MHz. The same on-demand control returned the same output at 45.98 then 39.91 tokens/s. Hardware and storage conditions affect the observed speed.

The relaxed configuration cleared **one of two** direct Python checks. The tables prefix generated 1,536 tokens with no parseable function in the checked text and 9.78% repeated windows. The earlier BF16-table experiment with this acceptance setting also missed that check. Both standard configurations cleared both Python checks. The relaxed figures above cover reasoning only, and this configuration was excluded from the notebook.

### More speed with IQ4_NL already in RAM

The IQ3 depth sweep kept all eight experts, 114,688 tokens of capacity, F16 KV and the same IQ4_NL lookup in RAM. Its control used the earlier relaxed depth-2 settings, a draft temperature multiplier of 0.45, acceptance factor 0.055, top-k 20 and top-p 0.95. The selected profile changed to depth 7, multiplier 0.22, acceptance factor 0.02, guard 20, top-k 64 and top-p 1. Both use a Q4 draft on GPU 1. The target distribution changes.

| Matched prompt | Prior RAM t/s | Selected t/s | Change | Repeats before → after |
|---|---:|---:|---:|---:|
| arc191_c | 90.38 | 104.88 | +16.0% | 1.93% → 0.67% |
| abc396_g | 86.45 | 95.47 | +10.4% | 1.85% → 1.06% |
| arc196_d | 91.88 | 97.61 | +6.2% | 0% → 0.32% |
| abc391_d | 87.08 | 89.82 | +3.1% | 0% → 0.45% |
| Pooled | 88.89 | **96.65** | **+8.7%** | 0/4 identical |

Including prompt processing and streaming, the same pairs rose from 84.21 to **91.20 tokens/s (+8.3%)**. They used 8,192 output tokens per setting. The two configurations took turns going first. Both read zero bytes from disk during generation. Mean clocks were 1,373 and 1,336 MHz. The earlier comparison to the initial DFlash2 profile used a different token limit and build. Multiplying the two percentage changes would give an unverified total.

On the first selection prompt, the fastest depth using standard sampling was 2 at 75.05 tokens/s. With guard 20, the best was 7 at 101.23. On two selection prompts the latter averaged 98.71 versus 96.48 for the more conservative guard-8 depth-3 configuration and 75.60 for standard depth 2. The earlier relaxed depth-2 control stopped at 2,031 of 2,048 tokens on the second prompt and triggered a text check. We excluded it from the two-prompt totals. The four matched pairs in the table used separate prompts.

## Fixed IQ3 settings on four new prompts

**Standard IQ3 exceeded the 20% goal for reasoning decode.** It kept the BF16 n-gram shard, all eight active experts, F16 KV and the 114,688-token context allocation. It used the alternate runtime, a Q4 DFlash2 draft on GPU 1 and two proposals per step. The previous setting used the original runtime, a Q8 draft on GPU 0 and three proposals. Both drafts use a 40,282-entry shortlist. Both targets use the full vocabulary with temperature 1, top-k 20 and top-p 0.95.

| Prompt | Original | Standard | Change | Relaxed |
|---|---:|---:|---:|---:|
| arc191_c | 44.82 | 60.89 | +35.9% | 64.29 |
| abc396_g | 41.82 | 58.93 | +40.9% | 54.57 |
| arc196_d | 49.95 | 51.95 | +4.0% | 69.72 |
| abc391_d | 35.88 | 41.83 | +16.6% | 58.47 |
| Pooled tokens/s | 42.50 | 52.26 | +22.9% | 61.23 |

The three configurations generated 6,656 tokens each, 1,664 per prompt, with no prompt cache. Two prompts ran original first. The other two ran in reverse order. The standard gain was **38.4%** on the first two and **11.0%** on the reverse two. Clocks across both cards averaged 1,211, 1,246 and 1,249 MHz respectively. The standard configuration averaged 77 MiB of server disk reads per response versus 95 MiB for the original. Since settings, cache residency and clocks all varied, the four pairs give a result for the combination. They cannot isolate the contribution of any one change.

Standard IQ3 saved 29.23 seconds of decoding across the four prompts. Including prompt processing and streaming, output throughput rose from 41.06 to 48.46 t/s. None of the four responses was byte-identical across settings. Sampling and draft choices can change the text even with a fixed seed. We have no correctness grades for these runs.

**Direct Python was a smaller win.** Two separate 1,536-token prefixes with reasoning off went from 61.87 to 75.44 t/s on interval operations and 63.29 to 61.74 on table operations. The standard profile produced parseable functions on both. The relaxed sampler accepted more proposals and increased reasoning speed by another 17.2% over standard. Its table output contained no complete function in the prefixes the parser checked. This excludes the timing from the direct code comparison. It does not show whether a longer response would pass. The relaxed profile stays experimental.

## First two prompts

The shortlist uses one run on each prompt to choose settings. These are selection scores. The matched results above use separate prompts.

With standard rejection sampling and all eight experts, depth 2 looked promising on both prompts. The IQ3 trial also switched to the alternate runtime and moved the Q4 draft to GPU 1. Q6 kept the Q4 draft on GPU 0. Both trials used the live settings build, which reserves space for up to seven proposals. Only two proposals were requested. The settings still need a separate comparison against the original server at a fixed depth.

| Model | Previous DFlash2 | Depth 2 | Change | Mean GPU clock at finish |
|---|---:|---:|---:|---:|
| IQ3 | 39.70 t/s | 57.58 t/s | +45.0% | 1,099 → 1,391 MHz |
| Q6 | 46.23 t/s | 54.98 t/s | +18.9% | 1,271 → 1,410 MHz |

These are pooled rates over the same two prompts per model. The clock readings are snapshots from the end of each run, averaged across both cards and both prompts. Faster clocks may explain part of the gains. The two-prompt screen alone cannot establish a repeatable 20% improvement.

| Q6 setting | First prompt | Second prompt | Pooled | Gain |
|---|---:|---:|---:|---:|
| Current DFlash2, depth 3 | 46.13 | 46.34 | 46.23 | — |
| Standard, depth 4 | 54.30 | 40.18 | 46.19 | −0.1% |
| Standard, depth 2 | 57.98 | 52.27 | 54.98 | +18.9% |
| Relaxed, depth 5, draft ×0.45 | 85.64 | 49.69 | 62.89 | +36.0% |
| Relaxed, depth 5, draft ×0.20 | 76.28 | 60.18 | 67.28 | +45.5% |

These are output tokens per second. Each cell covers 1,024 tokens per prompt. Both relaxed runs use an acceptance factor of 0.055 and a proposal cutoff of 20%. The single fastest Q6 run fell to third place on prompt two. The separate repeat of the first Q6 baseline reached 41.57 t/s. The selection calculation uses the first timing only. The first-pass chart pools both reference timings to show how the rates vary.

Reducing the expert count did little for this prompt. With standard sampling, Q6 measured 40.94, 40.19 and 41.59 t/s at 8, 6 and 4 experts. With the relaxed sampler and the same three expert counts, Q6 reached 85.64, 55.46 and 63.00 t/s. IQ3 reached 87.19, 65.19 and 67.59 t/s with the relaxed sampler. These are individual runs with varying device clocks.

## What counts as a gain

- The starting point is each model’s **previous DFlash2 configuration**. Plain decoding appears separately so the gain from adding speculation never counts toward a further 20%.
- For the first pass, the IQ3 reference uses the Q8 draft with 40,282 output candidates, three proposed tokens on CUDA0, F16 KV and a 114,688-token context. Q6 uses the Q4 draft with the same shortlist and placement, F16 KV and 57,344 tokens. Both verify against the full target vocabulary.
- The first sweep generates 1,536 tokens for IQ3 or 1,024 for Q6 on a coding prompt. Later caps vary by experiment to keep most outputs around 20–30 seconds. We hold the token count fixed within each comparison, so the slowest and fastest trials can fall outside this range. The short prompts leave most of the configured context empty.
- Every trial first runs an untimed warm-up. The timed request uses the same seed and prompt within each comparison, with reasoning set to xhigh and no prompt cache. Unless marked otherwise, temperature is 1, top-k is 20 and top-p is 0.95. We record time to first token, decoding time, elapsed request time, both GPU clocks, how many draft tokens were accepted and the hash of the response.
- A short instruction and a screen for repetition, garbling and tiny output vocabulary catch some obvious failures. If the echo fails, the worker requires a correct final value on a short Python question. For relaxed sampling and expert changes, the worker also checks whether a tiny Python function parses and returns a value. None of these checks establish coding quality or equivalence to BF16. Truncated responses are never marked as solved.
- For each change, compare with its immediate parent on the same prompt. For the total gain compare against the repeated reference, pooling tokens and elapsed decode seconds. Percent gains on separate branches cannot be added.
- The leaders face a second prompt. After selection the winner and reference run in both orders. Matching uses the prompt hash, seed, output budget and number of generated tokens. These repeats help catch clock effects and noisy wins. Repeating a seeded prompt provides timing evidence for that prompt only.
- Changing a draft model, its temperature or its vocabulary while keeping the usual rejection rule still lets the target verify the proposals. Outputs can diverge under the same seed. The relaxed acceptance rule changes the target distribution, so its measurements are labeled separately. Quant changes and reduced-precision device transfers are also identified.

## What changed

The initial Q6 trial used a 20-token echo. Plain decoding and both draft sizes all returned 87 characters and missed the exact string. The run did not retain the echo text or its stop reason, so the cause is unresolved. The three 1,152-token timings stay in the private diagnostic log only. I stopped that sweep and replaced the queued IQ3 job before it used the same check. Subsequent runs give the echo up to 256 tokens and log whether it finished.

| Test | What it changes | Why it could help |
|---|---|---|
| Draft weights and shortlist | Q8 or Q4 draft, full head or reduced head | Reduce the work needed for proposals |
| GPU placement | Move the draft and optionally give it its own copy of the input embeddings | Reduce PCIe traffic or balance clock throttling |
| Split mode | Give each GPU complete layers, or divide each layer between them | Use both memory buses at once when communication is cheap enough |
| Runtime | Compare the established Qwen4 build to a separately pinned fork with the CUDA device fix | Reduce repeated graph and CPU work |
| Draft graph reuse | Give masked tokens and injected embeddings separate graph allocations | Keep the DFlash2 token graph ready when injection changes size |
| Draft depth | Verify multiple proposals in one target pass | Trade the cost of a larger pass against the number accepted |
| Adaptive draft depth | Use how many proposals the verifier recently accepted to select a short or long block | Spend less time on long blocks with frequent rejections |
| Later proposals | Vary draft temperature by position or favor a token whose next distribution has a clear peak | Increase the number of proposals accepted per target pass |
| N-gram placement | Compare a host lookup with the same compressed table on GPU 0, keeping the layer split fixed | Reduce disk reads and transfers |
| Draft temperature | Make the proposal distribution sharper | Check whether the verifier accepts more proposals |
| Relaxed acceptance | Give more weight to proposals inside the filtered target vocabulary | Improve acceptance with a possible change in answers |
| CUDA dispatch | Compare vector and matrix kernels at the actual draft and verification widths | Avoid a slow kernel around the batch-size boundary |
| Routed experts | Change how Turing reads packed signed weights and handles 512-column projections | Use idle threads and reduce integer work |
| Q4 expert weights | Repack 120 routed tensors from Q6_K and Q5_K into Q4_0. Keep all other weights including the Q8 n-gram table | Cut routed weights from 25.28 GB to 18.12 GB. This changes model precision |
| Top-k sampling | Group the 20 most likely token IDs and their scores for every output position in one GPU pass | Let the CPU finish sampling from the small candidate lists |

The experimental acceptance rule uses the [revised Rhyolite 502 formula](https://github.com/Nesbesss/rhyolite/blob/33ab33d520c2c3728ef29a911a8374d6ca89655b/docs/precision/rhyolite-samplers.md). Our research build applies the flag on seeded requests for reproducibility, exempts control tokens and optionally restricts the boost to high-ranked target choices. It is an adaptation. The normal setting leaves the original denominator unchanged. Neither setting replaces the verifier with synthetic draft acceptances.

## What the first measurements show

The first IQ3 depth sweep peaked at two proposals with standard acceptance. The rates at depths 2 through 7 were 61.72, 40.99, 51.37, 45.87, 42.48 and 43.32 tokens/s. With a 0.45× draft temperature and acceptance factor 0.055 they were 75.88, 70.46, 71.50, 68.69, 65.24 and 61.89 tokens/s. These are one-prompt measurements. The two sweeps differ in both temperature and acceptance.

The confidence cutoff illustrates why repeats matter. At depth 2 the runs with no cutoff and a 20% cutoff gave 75.88 and 87.19 tokens/s. Both generated **identical text over 1,536 tokens** and accepted exactly 961 of 1,147 proposals. The higher rate alone offers little evidence for a cutoff improvement.

With Q6 on the first prompt, moving the draft and changing runtime dropped the rate from 46.13 to 42.00 tokens/s. Holding the stock runtime and GPU 0 fixed, the 0.45× proposal temperature measured 46.60. Adding relaxed acceptance at 0.60, 0.28 and 0.055 measured 55.88, 58.76 and 67.78 tokens/s. The fastest run lasted just 15.1 seconds. Later tests use larger output budgets.

The DFlash2 graph experiment alternated injected embeddings and masked token blocks in two small CPU fixtures. Each reused 374 of 392 token graphs, up from zero. All 250,880 lattice values agreed exactly. The same fixtures passed under AddressSanitizer. This checks graph state handling on CPU. Only the two-T4 tests measure the effect on generation speed.

The Q6 run also repeated its output at the 20% cutoff. Both the unmodified cutoff and the 20% cutoff accepted exactly 782 of 1,198 proposals. They measured 72.10 and 85.64 tokens/s. The latter took 12.0 seconds. Both temperature and clock speed can vary during a single run, and the same output can benefit from repeated n-gram lookups. The follow-up scripts record two samples of GPU clocks and power per second plus server disk reads and page faults between the first and last generated tokens. These counters cover the whole server process. They cannot isolate the n-gram table by themselves.

The [matrix timings](data/speed-matrices.csv) use real quantized weights, synthetic activations and one T4. Each shape ran in both orders. At four columns, switching from the vector kernel to the matrix kernel reduced time for the 248,320-row Q6_K output projection from 3.88 to 2.93 ms. It increased the Q8 shared expert projection from 7.61 to 11.19 µs. That rules out a blanket switch. The two paths picked the same highest-scoring token for all 675 vectors, but only 5 of 45 fixtures were bit-identical. The largest relative L2 difference was 0.102%. The first screen required less than 0.01% and kept every default. The separate kernel experiment allows up to 0.15% for speed exploration with the same top choice and stable repeats. The chart labels those non-default runs MMQ.

On the first IQ3 prompt the static fork and its adjustable version generated identical text, with 930 of 1,810 draft tokens accepted. Their speeds differed by 10.9%. Their GPU clock snapshots were 1,065 / 1,320 MHz and 855 / 1,065 MHz, and the adjustable version reserved space for seven proposals. Those differences make a single before-and-after measurement unreliable. Read the separate paired timings for confirmation.

## Repeated Q6 output and the n-gram table

The next Q6 worker repeated one prompt four times in the same process, at depth 5 and acceptance factor 0.055. Each run produced the same 1,664 tokens and accepted exactly 1,271 of 1,958 draft tokens. The process read counters cover the interval between the first streamed token and the end of generation.

| Order | Proposal cutoff | Tokens/s | Server disk reads | Mean clock across GPUs |
|---|---:|---:|---:|---:|
| 1 | Off | 60.43 | 67.36 MiB | 1,177 MHz |
| 2 | 20% | 86.07 | 0 MiB | 1,301 MHz |
| 3 | 20% | 85.69 | 0 MiB | 1,290 MHz |
| 4 | Off | 85.25 | 0 MiB | 1,274 MHz |

Repeating the exact same configuration in runs 1 and 4 raised speed by 41.1%. Pooling the two warm cutoff runs gives just 0.7% above the final no-cutoff run. Clock and disk activity both changed. The read counter includes all server files. It cannot identify the lookup table on its own. This is why the next comparison tests reading the Q8 n-gram shard into host memory before generation.

The controlled pre-read run started with 0.015% of the Q8_0 lookup file’s pages in RAM. Reading the entire file and checking its SHA-256 took **88.26 seconds**. Immediately afterwards, Linux reported just **15.53%** of the pages resident. A full pass over the file therefore left most of it on disk.

All five full-length pairs produced identical text. The three reasoning prefixes totalled 4,416 tokens per setting. Pre-reading reduced server disk reads from 238 to 203 MiB and decode time by 1.125 s per 1,000 tokens. The two Python modules totalled 3,072 tokens per setting. Disk reads fell from 137 to 111 MiB and decode time by 0.659 s per 1,000 tokens. Average GPU clocks were also higher with pre-reading, by 47 MHz on reasoning and 34 MHz on Python. The pre-read would take about 78,000 reasoning tokens or 134,000 Python tokens to earn back its startup cost if those gains continued. I left it off by default.

A separate experiment disables memory mapping and lazy loading, then checks the server’s own anonymous memory and swap usage. File-cache residency and process memory are different measurements.

## IQ3 adaptive depth and draft probabilities

The IQ3 session produced 114 timing records across four stages. Three were warmups. Of 111 measured outputs, 110 cleared the quick checks. One direct Python prefix lacked visible code. The four saved logs, including that exclusion, matched the worker's session hashes.

The last stage compared 51 outputs against a fixed depth-2 draft on the fast runtime. We varied draft temperature, the distribution at later positions, the bias toward a predicted continuation and the maximum draft length. The target sampler remained standard for the main comparisons. The relaxed trials were separate diagnostics.

- The first 1,472-token baseline ran at 52.40 t/s. Repeating the same prompt and seed later gave 73.04 t/s as disk reads fell from 66 MiB to zero. A single first-run comparison would overstate most improvements here.
- Adaptive rules capped at four proposals reached 56.33 t/s at best. The best cap of six reached 52.05. Changing the draft temperature at later positions helped the fixed depth-3 run from 46.66 to 55.89 t/s with a multiplier of 0.4. At depth 5 it moved from 37.10 to 45.94 t/s. All of these figures use one screening prompt.
- A draft bias of +2 at depth 2 won the two-prompt screen. On two different prompts it changed 62.46 → 66.86 and 63.21 → 58.15 t/s. The pool fell from 62.83 to 62.20 t/s (−1.0%) and request throughput fell from 60.04 to 59.51 (−0.9%). GPU clocks averaged 1,324 and 1,332 MHz. We kept the original draft rule.

## Q6 adaptive depth and draft probabilities

The Q6 session saved 119 outputs across four stages. The last stage used the original on-demand Q8 table, a Q4 draft on GPU 0, eight experts and a capacity of 57,344. Its 54 timed outputs each contained 1,472 tokens. We kept the original draft rule.

| Q6 change | First prompt | Second prompt | Pooled | Pooled change |
|---|---:|---:|---:|---:|
| Standard depth 2, bias −0.65, selection | 48.65 → 59.34 | 56.80 → 57.70 | 52.41 → 58.51 | +11.6% |
| Same settings on two fresh prompts | 59.22 → 55.28 | 63.02 → 53.97 | 61.06 → 54.62 | −10.6% |
| Relaxed depth 5, bias +2, selection | 81.65 → 87.76 | 66.80 → 63.22 | 73.48 → 73.50 | +0.02% |

With the standard sampler, the selected bias also slowed full requests from 57.54 to 51.20 tokens/s on the two fresh prompts. Candidate runs read 49 MiB on average against 40 MiB for controls. Mean clocks were 1,351 and 1,407 MHz respectively. The relaxed comparison used draft temperature ×0.45, acceptance factor 0.02, top-k 64 and top-p 1.

Several single-prompt results looked promising. Scaling the temperature of later proposals by 0.4 raised depth 3 from 44.06 to 51.37 tokens/s and depth 5 from 35.42 to 46.14. Adaptive depth reached 54.86 with a cap of four and 53.74 with a cap of six. Repeating the unmodified depth-2 control alone raised throughput from 48.65 to 65.53. Reads fell from 62.36 to 0.29 MiB and mean clocks rose from 1,225 to 1,383 MHz.

## Separating two IQ3 sampler changes

The IQ3 speed sweep kept eight experts, the original BF16 table, a Q4 draft on GPU 1, depth 5, target temperature 1 and a draft multiplier of 0.22. Each cell covers the same prompt and 1,664 generated tokens. Mean GPU clocks ranged from 1,341 to 1,352 MHz.

| Target filter | Standard acceptance | Relaxed α = 0.02 | Speed change |
|---|---:|---:|---:|
| k = 20, p = 0.95 | 48.59 t/s · 32.4% accepted | 82.05 t/s · 68.1% accepted | +68.8% |
| k = 64, p = 1 | 44.89 t/s · 29.0% accepted | 86.70 t/s · 74.2% accepted | +93.1% |

Widening the filter alone slowed this run by 7.6%. With relaxed acceptance it added 5.7%. The combined change reached +78.4% relative to the upper-left cell. Both changes affect the output distribution. The experiment timed individual settings on one prompt and did not measure correctness.

With the earlier relaxed profile, enabling a 20% confidence cutoff appeared to raise speed from 71.54 to 89.05 t/s. Repeating in reverse gave 89.20 with the cutoff and 89.03 without it. All four hashes matched. Disk reads fell from 48 MiB on the first attempt to zero on the next three. The warm comparison leaves only +0.2% for the cutoff.

At depth 5, k = 64, p = 1, α = 0.02 and guard 20, the eight-expert run gave 88.23 t/s and the six-expert run gave 64.81. The latter also had lower clocks and more disk reads. The four-expert attempt reached **94.34 t/s but failed the separate syntax check**. It produced no visible Python in 384 tokens on that check. The timed sample also had 8.35% repeated windows versus 2.59% with all eight experts. It was excluded from selection.

### IQ3 with the original BF16 table on two other prompts

The top-20 guard at depth 5 won the second screen. It limits the relaxed acceptance rule to the 20 highest-ranked target tokens. The selected setup used all eight experts, k = 64, p = 1, draft temperature multiplier 0.22 and α = 0.02. The unguarded version tripped the repetition or malformed-text filter on the second screening question even though its separate Python syntax check passed.

On the two held-out prompts, the guarded run went from 43.42 → 86.77 and 44.95 → 72.17 tokens/s. Pooled throughput rose from **44.17 to 78.80 tokens/s (+78.4%)**, or **41.28 to 71.30 (+72.7%)** including prompt processing and streaming. Mean clocks increased from 1,182 to 1,286 MHz. Repeated ten-piece windows went from 0.17% to **9.91%** on the first prompt and 0.66% to 0.54% on the second. Neither text hash matched. This is a reason to check output quality before adopting the faster policy.

The two prompts, seeds, token limits and baseline output hashes also matched the earlier IQ4_NL table study. That study reached 89.84 tokens/s and had 3.62% and 0.52% repeated windows on its two fast runs. The two workers used different table formats, placement, depths, proposal temperatures and acceptance rules. Their 14.0% speed gap cannot be attributed to the lookup table alone.

## Separating two Q6 sampler changes

The Q6 speed sweep ran four settings in the same process, at depth 5 with a draft temperature multiplier of 0.45. All used 1,664 tokens on the same first prompt. The table’s control is depth 5 to isolate these two changes. The longer comparison above uses our prior depth 3 profile.

| Target shortlist | Acceptance | Draft tokens accepted | Output tokens/s | Change | Mean GPU clock |
|---|---|---:|---:|---:|---:|
| k 20, p 0.95 | Standard | 33.14% | 46.29 | — | 1,328 MHz |
| k 64, p 1 | Standard | 34.62% | 47.10 | +1.8% | 1,324 MHz |
| k 20, p 0.95 | Relaxed, factor 0.02 | 68.33% | 80.08 | +73.0% | 1,295 MHz |
| k 64, p 1 | Relaxed, factor 0.02 | 78.25% | 86.49 | +86.9% | 1,330 MHz |

Relaxation accounts for most of this speed difference. Widening the target shortlist improved throughput by 8.0% with relaxation and just 1.8% with standard acceptance. The wider shortlist and relaxed acceptance both change which outputs are likely. Each cell represents one generated answer. The server read 56–59 MiB during the two standard timings and 22–26 MiB during the relaxed timings, which can also affect the difference.

Restricting the boost to the target’s first 3, 8 or 20 choices yielded 68.61, 84.90 and 84.28 tokens/s. The top-8 restriction was only 1.8% below unrestricted relaxation on this question. It still alters sampling. Using a milder factor of 0.28 without the rank restriction yielded 58.59 tokens/s.

With the same relaxed settings and k 64, depths 1 through 7 gave 59.77, 71.11, 79.26, 80.66, 86.49, 77.60 and 78.73 tokens/s. Depth 1 accepted the largest fraction of proposals, 95.1%, but had the lowest throughput. Each verification step can produce more tokens at depth 5.

## Checking the first 100+ tokens/s result

The Q6 run with **4 of 8 active experts**, depth 7, k 64, p 1 and acceptance factor 0.02 reached **111.97 tokens/s** on the selection prompt. The 1,664 tokens took 14.86 seconds, shorter than the targeted 20–30 seconds. The matching eight-expert depth-7 run reached 78.73 tokens/s. The best eight-expert run on this question reached 86.49 tokens/s at depth 5.

The four-expert output reused 18.69% of sampled 10-piece windows, compared with 3.74% for eight experts at depth 7. There were 116 versus 163 distinct words and punctuation marks. The check lowercases text and samples a 10-piece window every three pieces. A repeated phrase can be legitimate, especially in code. The reduced variety makes the single peak a poor estimate for new work. The speed data includes both repetition and vocabulary counts so this trade-off is visible.

On prompt two the same four-expert setting fell to **51.17 tokens/s** and 2.12% repeated windows. The GPU clock average also fell from 1,344 to 757 MHz. This change in hardware speed and output mix prevents a clean estimate of the expert-count effect. The fastest setting on the second prompt kept all eight experts and limited relaxed acceptance to the target’s top eight tokens.

| Q6 setting | First prompt | Second prompt | Both prompts, tokens/s |
|---|---:|---:|---:|
| Previous DFlash2, depth 3 | 43.29 | 45.20 | 44.22 |
| 8 experts, depth 5, unrestricted relaxation | 86.49 | 52.05 | 64.99 |
| 8 experts, depth 5, top-8 guard | 84.90 | 56.12 | 67.57 |
| 4 experts, depth 7, unrestricted relaxation | 111.97 | 51.17 | 70.24 |

This selection used the first 1,664-token timing for each prompt and setting. The separate repeat of the first control reached 37.58 tokens/s. The four-expert setting advanced to the next two prompts because it took the least time in total.

On those next two prompts, the old DFlash2 configuration and the four-expert candidate ran in both orders. The timings were 45.32 → 65.51 and 54.10 → 77.34 tokens/s. The candidate kept the original Q6 weight files but activated **four experts per token instead of eight**. It also changed the proposal count from 3 to 7, multiplied the draft temperature by 0.45, widened the target from k 20 and p 0.95 to k 64 and p 1, and used relaxed acceptance at 0.02. The result measures that whole combination.

The candidate was faster by 44.6% and 43.0% on the individual prompts. Mean GPU clocks were lower on both candidate runs, 1,021 vs 1,108 MHz and 1,091 vs 1,159 MHz. The combined rate including prompt processing and streaming was 45.35 → 63.36 tokens/s. Both outputs passed the basic text checks. Neither matched its control, and neither was scored. The more aggressive model has a different routing and sampling policy.

## Q6 at 2,304 tokens per output

The longer speed test kept the original Q6 weights, on-demand Q8 table, 57,344-token allocation, temperature 1, top-p 1 and relaxed acceptance factor 0.02. On the first question, `abc394_e`, cutting the expert count had very different effects depending on how many tokens the draft proposed. Each row changes only the number of active experts between its two columns. Changing the number of experts changes the target model.

| Draft and sampling | 8 active t/s | 4 active t/s | Repeat rate · 8 → 4 |
|---|---:|---:|---:|
| Depth 3 · k 64 | 64.38 | 68.30 | 0.78% → 0.51% |
| Depth 5 · k 64 | 73.35 | 69.52 | 8.57% → 1.54% |
| Depth 6 · k 64 | 66.57 | 87.10 | 5.56% → 11.71% |
| Depth 7 · k 64 | 67.55 | 107.94 | 5.68% → 17.19% |
| Depth 7 · k 32 | 72.72 | 106.04 | 4.61% → 7.27% |
| Depth 7 · k 128 | 80.21 | 113.44 | 4.99% → 10.64% |
| Depth 7 · k 64 · draft ×0.33 | 71.93 | 113.73 | 4.72% → 30.35% |
| Depth 7 · k 64 · draft ×0.60 | 68.11 | 77.31 | 4.09% → 1.78% |
| Depth 7 · k 64 · top-8 guard | 62.90 | 66.54 | 3.55% → 3.76% |
| Depth 7 · k 64 · top-3 guard | 57.16 | 57.99 | 1.51% → 0.26% |

The draft temperature multiplier was 0.45 except where marked. **The single highest speed had 30.35% repeated windows.** The 113.44 t/s sample used k = 128 and had 10.64% repetition. It took 20.31 seconds and delivered 106.41 tokens/s including the prompt. The model read 24 MiB from disk. For comparison, eight experts at k = 128 read 36 MiB and at k = 64 read 75 MiB. Different generated tokens can drive different lookup reads, acceptance and clocks. We cannot assign the whole gain to a faster kernel.

The selected four-expert setting for the repeat check was fixed in advance at depth 7, k = 64 and draft ×0.45. Only 3 of 6 prefixes met both the length and output criteria. One stopped naturally at 1,755 tokens. The worker flagged another reasoning output and found no complete top-level function in the 111.12 t/s Python intervals prefix. That prefix repeated 25.43% of windows. The separate Python tables prefix passed at 79.98 t/s. None of the 100+ t/s peaks here is a sustained result across prompts.

Only three of the six comparisons survived both settings. The four-expert setting ran first in all three. Two were faster, and all were below 100 tokens/s. This order imbalance disqualifies the result from the pooled ranking.

| Same prompt and 2,304 tokens | 8 experts · depth 5 | 4 experts · depth 7 | Change |
|---|---:|---:|---:|
| 3722 | 71.51 t/s | 82.94 t/s | +16.0% |
| abc390_f | 87.30 t/s | 79.59 t/s | −8.8% |
| Python tables | 70.73 t/s | 79.98 t/s | +13.1% |

The eight-expert control also produced different output hashes on the same initial prompt and seed. Both runs had identical launch arguments, sampler controls, model and CUDA library hashes. The first ran after a 224-token warm-up on an existing server. The last used a freshly started server and 553 warm-up tokens. Rates were 73.35 and 69.86 t/s. The different outputs make this a measure of whole-run variability. The timing alone cannot isolate a hardware change.

## Lookup table sizes

The IQ3 experiments can use three tables with the same 160,003,584 rows and 128 values per row. The conversion read the original BF16 table and used the pinned ggml quantizer on Kaggle. The conversion and verification took 1,797 seconds. The output’s length matches its manifest. Each worker verifies the new file’s SHA-256 before use.

| Lookup weights | Shard size | Share of BF16 | Source |
|---|---:|---:|---|
| BF16 | 40,960,917,696 B | 100% | Original GSQ-RCO second shard |
| Q8_0 | 21,760,487,616 B | 53.1% | Original UD-Q6_K second shard |
| IQ4_NL | 11,520,258,272 B | 28.1% | Converted directly from the BF16 table |

Preloading the existing table changes when disk reads happen. Switching to Q8_0 or IQ4_NL also changes the model’s lookup values. The size reduction alone says nothing about speed or quality.

### IQ3 lookup timing on the first prompt

The IQ3 lookup notebook kept 8 active experts, F16 KV, a 114,688-token context and the same 1,664-token output limit. The earlier DFlash2 configuration measured 44.87 tokens/s. The following rows use a Q4 draft on GPU 1 at depth 2. A repeat reruns the exact request with prompt caching disabled. The disk counter covers all files read by the server during decode.

| Lookup and sampler | First run | Exact repeat | Disk reads in MiB | Mean GPU clock in MHz |
|---|---:|---:|---:|---:|
| BF16 · standard | 50.92 t/s | 72.97 t/s | 83 → 0 | 1,226 → 1,358 |
| BF16 · relaxed | 70.07 t/s | 86.64 t/s | 48 → 0 | 1,362 → 1,345 |
| Q8_0 pre-read · standard | 56.80 t/s | 72.56 t/s | 54 → 0 | 1,273 → 1,349 |
| Q8_0 pre-read · relaxed | 74.26 t/s | 85.87 t/s | 38 → 0 | 1,347 → 1,333 |
| IQ4_NL pre-read · standard | 73.05 t/s | 74.88 t/s | 0 → 0 | 1,337 → 1,365 |
| IQ4_NL pre-read · relaxed | 84.43 t/s | 84.23 t/s | 0 → 0 | 1,353 → 1,344 |

Pre-reading and hashing Q8_0 took 90.97 seconds and raised file residency from 1.11% to 38.10%. A separate on-demand run of the same Q8_0 request had already generated 1,664 tokens at 41.73 tokens/s, with 102 MiB of reads and a 1,029 MHz average.

Pre-reading and hashing IQ4_NL took 49.68 seconds and raised file residency from 2.03% to 100%. The same standard output ran at 45.66 tokens/s before this step, with 95 MiB read and an average clock of 1,119 MHz. All four timed requests after the pre-read showed zero disk reads. The two relaxed runs still used all eight experts. The six pairs each produced identical text within the pair. Prior reads and clock changes limit the comparison, so these repeats stay out of the matched-prompt results.

The initial Q8_0 direct load took 169.61 seconds. The check counted 0.42 GB of anonymous memory and missed 22.85 GB of shared memory. The process showed zero swap. This attempt ended before generation and contributes no speed measurement. Follow-up workers count both kinds of resident memory, exclude file mappings, require zero swap and check total resident size. Seven fixtures exercise the revised check, including the actual Kaggle counters, a file-only mapping and a swapped process.

### Two prompts with the 11.52 GB IQ4_NL table

The [step chart](speed.html) compares the same two prompts and seed settings at each step. Choose **IQ3 · n-grams** and use the selector for speed, disk reads, mean clocks or draft acceptance. These are exploratory timings. The faster settings changed both computation and the conditions on the GPUs.

| Change from preceding step | Decode | Increment | Including prompt | Server reads | Clock |
|---|---:|---:|---:|---:|---:|
| Previous DFlash2, depth 3 | 41.20 t/s | — | 39.41 t/s | 205.9 MiB | 1,197 MHz |
| T4 fork, Q4 draft on GPU 1, depth 2 | 46.55 t/s | +13.0% | 44.05 t/s | 190.1 MiB | 1,153 MHz |
| IQ4_NL n-grams in RAM | 73.32 t/s | +57.5% | 69.49 t/s | 0 MiB | 1,328 MHz |
| Relaxed acceptance at 0.055 and draft temperature ×0.45 | 87.40 t/s | +19.2% | 81.96 t/s | 0 MiB | 1,343 MHz |

The largest observed step combined compression and placement. The BF16 shard is larger than host RAM. The smaller table fit, eliminating measured reads during decode. Higher clock speeds also helped. Each row includes 3,328 tokens, with server launch and model staging excluded. Earlier configurations used the full 248,320-token target vocabulary, just like these.

The second prompt, `3717`, ran the direct allocation first and the file pre-read second. Both placements used the same depth-2 draft and all eight experts. Each cell below pools 3,328 decoded tokens across the two prompts. The second sample kept 100% file residency after a 47.95-second pre-read.

| Placement | Standard | Relaxed |
|---|---:|---:|
| Pre-read file | 72.97 t/s | 87.13 t/s |
| Direct RAM | 73.32 t/s | 87.40 t/s |

Direct RAM led by 0.49% with standard sampling and 0.30% with relaxed sampling. That is too close to pick a winner. Each prompt ran standard sampling first. The relaxed sampler accepted more draft tokens but can change the answers. These two screening prompts are separate from the comparison with the previous DFlash2 configuration.

The initial IQ4 direct load took 111.71 seconds, with 11.94 GB anonymous memory, 1.09 GB shared and zero swap. The file-based load took 69.32 seconds on its first launch, plus 49.68 seconds for the pre-read. These timings exclude staging from the Kaggle mount and include different cache conditions.

### CUDA lookup for short rows

An isolated CPU vs T4 comparison checked **1,226,496 values** per backend with zero differences. The first server trial then failed its library check. The server executable was a symlink. The backend loader searches the directory of the real executable, which still contained the original CUDA library. Two attempts stopped before recording a speed. The retry worker copies the executable into the directory with the patched library and verifies its mapped path, hash and active 128-wide lookup before crediting a GPU measurement.

The IQ4_NL shard has 128 values per row. In the [b13171 CUDA backend](https://github.com/ggml-org/llama.cpp/blob/b13171/ggml/src/ggml-cuda/ggml-cuda.cu) the IQ4_NL row lookup requires a multiple of 256. Placing the tensor on GPU 0 alone would not demonstrate that the lookup runs there. The trial backend decodes four 32-value blocks for a 128-value row and keeps the existing kernel at width 256. I tested the reference values on CPU for both widths, including all 256 byte patterns, four scales and repeated row IDs. All 1,226,496 values agreed. The T4 worker checks the same values on GPU and requires an execution marker in the server log. The host and GPU trials use the same CUDA backend and layer split.

## IQ3 n-grams on a T4

The placement test put the 11.52 GB IQ4_NL lookup table on GPU 0. The draft stayed on GPU 1. The model still fit at a capacity of 114,688 tokens with a 19/81 layer split and F16 KV. A patched CUDA row lookup handled the table’s 128-column rows. The worker checked the loaded library and required a marker from that path. Each T4 matched all 1,226,496 reference values in the CPU fixture. Those checks cover the lookup operation only.

The paired control used a pre-read CPU table with the same split, model, eight active experts, depth-2 draft and standard sampling. Each run generated 1,664 tokens.

| Prompt | CPU t/s | GPU 0 t/s | Change | Same output |
|---|---:|---:|---:|---|
| 3717 | 52.59 | 52.68 | +0.16% | Yes |
| 3722 | 55.56 | 56.69 | +2.04% | Yes |
| **Pooled** | **54.03** | **54.61** | **+1.07%** | **2/2** |

Including prompt and streaming, throughput went from 52.19 to 52.77 tokens/s (+1.10%). On the separate screening prompt, even placement with the CPU table reached 62.75 t/s. Moving to a 19/81 split gave 54.82 t/s on CPU and 55.12 on GPU after a repeat. GPU 0 averaged 624 MHz with the lookup on it, versus 1,436 MHz with even placement and the CPU table. The timing includes the effect of this clock difference. Keep the table in host memory for this pair of T4s.

## Choosing output lengths

The pre-read trial’s `abc394_b` response stopped naturally after 72 tokens. It is retained in the timing log and excluded from the fixed-length comparison. The input did not exhaust the context window. To avoid short timing intervals in later workers, I selected problems using the lengths in the [earlier generation log](data/coding-by-problem.csv). The selection ignores solution scores.

The follow-up on the four-expert peak uses 2,304 tokens per timed response. It reuses long questions to compare both settings at the same output length. The fixed-profile comparison reserves four separate questions, `arc191_c`, `abc396_g`, `arc196_d` and `abc391_d`. Direct Python module writing is shown separately from reasoning. A visible function definition is a syntax check. Generated code is neither executed nor scored.

The Q6 combination run initially used four different questions with short historical completions. I chose those indices without checking their lengths. Its first two controls ended at 57 and 156 tokens against a budget of 1,664. The timing logs keep these rows with `usable=False`. The two Python prompts, the depth sweep on long prompts and the 114,688-token allocation check use separate comparisons.

I replaced the queued IQ3 submission before it started. The corrected IQ3 worker and remaining contest-question tests reuse the four fixed-profile questions above. For each of those four questions the shortest prior output across six runs was at least 4,055 tokens. The new preflight checks the prompt IDs, the requested length and separation from selection prompts. These questions are held out from each worker’s parameter search and have appeared in earlier runs.

## Experimental draft controls

The adaptive experiment compares different policies with a fixed **depth 2** control in the same running server. It resets the policy for each request. For a standard sampler, the verifier receives the actual normalized proposal probabilities after any temperature or look-ahead adjustment. The experimental relaxed settings are reported separately. Local C++ checks with address and undefined-behavior sanitizers covered 17,920 block choices and 254,880 proposal weights. They test implementation details only.

## Compact draft selection

The Q4 draft already projects onto 40,282 vocabulary rows. The original DFlash2 selector then expands them into 248,320 rows, fills missing entries with negative infinity and looks for the best 16. The trial build finds those 16 before expansion and translates only their IDs. The target still verifies against the full vocabulary. The **83.8% reduction is in rows searched by this one draft operation**. It does not predict the change in overall speed.

I compared the two selectors with the separate graph cache and the skipped anchor independently turned on and off. Four combinations on a tiny synthetic 64-to-128 token mapping produced 501,760 identical values. A second fixture without a map produced another 501,760 identical values. The test checks the full selector output for block lengths 2 through 8. GPU ranking of ties can differ. The T4 experiment checks the ordered IDs and transition scores on the real draft before admitting this change to a generation trial.

The full-size CPU check used 40,282 distinct IDs from 248,320, with both shuffled and sorted mappings at widths 1 through 8. All 1,152 selected IDs and scores matched. I checked the edge IDs 0 and 248,319 by score because ggml leaves the order of the best 16 unspecified. The GPU check reports changes to that order separately. It aligns the successor and predecessor scores by token ID before comparing the two selector tables. A change of order can affect a seeded draw even with identical candidate sets and scores.

## IQ3 time per generation step

The [cycle measurements](data/speed-phases.csv) cover 2,380 complete cycles and 9,061 recorded transfers. The two warm depth-3 runs with the draft on GPU 0 used one prompt and returned the same 1,280 tokens. They averaged 2.60 output tokens per cycle. Each row below is the mean across 918 cycles.

| Work | ms per cycle | Share |
|---|---:|---:|
| Verify proposals with Qwen4 | 35.454 | 88.2% |
| Generate proposals with DFlash2 | 4.033 | 10.0% |
| Host sampling | 0.066 | 0.2% |
| Remaining work | 0.636 | 1.6% |
| Total | 40.188 | 100% |

GPU copies occupied 0.173 ms per cycle inside those intervals. Moving the draft to GPU 1 reduced the transferred volume from 448 to 288 KiB per cycle, while throughput went from 64.85 to 63.63 t/s. CPU sampling on GPU 0's configuration took 1.738 ms per cycle and yielded 63.18 t/s. The four traced depth-3 runs and both controls returned identical text. All were short runs on one worker.

At the same acceptance rate, a 20% speed increase would require cutting 6.70 ms per cycle. Removing the entire 4.03 ms draft would fall short. Reducing verification alone would require about 18.9% of its time. Increasing the number of accepted tokens per cycle can also help.

**Warm-up mattered.** With timers off and identical settings, the first run did 35.58 t/s with 87.5 MiB of server disk reads. The repeat did 64.25 t/s with no reads. Mean GPU clocks also rose from 1,007 to 1,318 MHz. We cannot assign that difference to the cache alone. The depth-2 run generated a different answer, read 70.3 MiB and achieved 42.94 t/s. It does not isolate a change in draft depth.

## Q6 time per generation step

The Q6 timing session recorded 2,439 full cycles across five traces. All 2,439 contained transfer measurements with 9,280 GPU copy events in total. With IQ3, that makes 4,819 cycles and 18,341 copy events. Q6 used its original table with on-demand reads. IQ3 had warm disk pages for the depth-3 traces. Comparing the two times directly would conflate the model, clock rate and storage conditions.

| Q6 stage at depth 3 on GPU 0 | ms per cycle | Fraction of cycle |
|---|---:|---:|
| Target verification | 55.291 | 91.57% |
| Draft | 4.361 | 7.22% |
| Sampling | 0.066 | 0.11% |
| Other | 0.666 | 1.10% |
| Total | 60.384 | 100% |

These are weighted means over 952 cycles from two 1,280-token traces with the same prompt and seed. The 0.168 ms of copies per cycle is already included. Moving the draft to GPU 1 reduced the copy volume from 448 to 288 KiB and copy time from 169 to 107 microseconds per cycle. Decode speed changed from 41.47 to 42.40 t/s. Moving the sampler to CPU increased the sampling time to 1.685 ms and the run fell to 35.54 t/s. The latter also had lower GPU clocks, 860 versus 1,084 MHz, so the sampler alone cannot explain the slowdown.

Depth 2 cut cycle time from 61.03 to 50.74 ms compared with the first depth-3 trace. It also emitted fewer tokens per cycle, 2.26 versus 2.52. Net speed rose from 41.47 to 44.49 t/s. This comparison used one prompt. Depth 2 changed the text. All depth-3 traces had the same output hash.

## Profiling method

The server timing build measures one full draft and verification cycle at a time. Drafting includes the call that prepares proposals. Verification runs from submission of the target batch through its existing synchronization and includes on-device filtering. Sampling measures the host call for rejection and token selection. The remaining interval includes preparation, rollback, output handling and scheduling. Tracing is disabled in speed comparisons.

The CUDA transfer build records events on the stream that copies tensors between GPUs. Their elapsed time can overlap the stages above. Adding it to the cycle time would count some work twice. A copy requested between devices may be routed through host memory. These figures do not establish direct GPU peer access.

Each timing probe drops the first 8 and last 24 cycles to allow for delayed event reporting and excludes partial drafts. The chart requires at least 60 full cycles with copy measurements present on at least 90% of them. The same build runs with timers off and on to check the effect of tracing.

## Reproduction

Use the [notebook](Qwen4-T4.ipynb) to run Q6 with either memory policy. The [data catalogue](data/README.md) and [analysis code](scripts/) describe how to recalculate the comparisons. The [patch archive](patches/README.md) records the source revisions used for separate runtime experiments. The archive excludes weights, compiled libraries, private job logs and hidden tests.
