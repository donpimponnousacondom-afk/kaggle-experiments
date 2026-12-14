# What changed the speed?

[Run Qwen4](../README.md) · [Output quality](quality.md) · [Measurement tables](../data/README.md) · [Lab notes](../speed-notes.md)

On two Tesla T4s, **loading the n-gram table into host RAM** gave the most convincing improvement for someone who wants to keep Q6's normal behavior. Six matched continuations took **124.42 seconds** of decoding in RAM, down from **172.26 seconds** with on-demand reads. Both sides produced 8,960 tokens.

![Six pairs of matched responses, ranging from a 26.1 to a 52.6 percent decode gain.](../figures/q6-pairs.png)

## What the comparison controls

We held the Q6 weights, original Q8_0 lookup table, eight active experts, F16 KV cache, DFlash2 Q4 draft on GPU 0, depth three, proposal method, target sampling and 57,344-slot allocation fixed. Three pairs started with each setting. All six output digests match, including reasoning. Four prompts produced 1,472-token reasoning prefixes and two produced 1,536-token Python prefixes. The speed run did not grade these as finished solutions.

| Measured quantity | On demand | In host RAM |
|---|---:|---:|
| Pooled decode rate | 52.01 tokens/s | 72.01 tokens/s |
| Pooled request rate including prompt and streaming | 48.68 tokens/s | 68.60 tokens/s |
| Mean server reads per reasoning output | 73.2 MiB | 0 MiB |
| Mean server reads per Python output | 65.1 MiB | 0 MiB |
| Mean GPU clock across the six outputs | 1,197 MHz | 1,402 MHz |

[Per-output records](../data/speed-steps.csv) and [matched pairs](../data/speed-standard.csv) capture timing and GPU clocks. The observed 38.4% includes a 17.1% rise in clock frequency. The lower read volume is consistent with the loading change. Timing alone cannot attribute a precise fraction of the gain to each cause.

### Time before generation

![Staging took 234.1 seconds. Server load times varied from 124.1 to 266.1 seconds.](../figures/startup.png)

The 21.76 GB lookup brought resident server memory to 22.88 GB with zero reported swap. [These timings](../data/loads.csv) start from private Kaggle inputs. A cold download and compile add time. The first and second on-demand launches differed by 142 seconds, more than the 47.84 seconds saved in the six measured continuations. For a single short chat, startup may dominate the entire session.

## Which changes carry a risk?

![Separate comparisons for standard sampling, relaxed acceptance, compressed tables and four-expert routing.](../figures/speed-comparisons.png)

| Study | Baseline → candidate | How to interpret it |
|---|---|---|
| Q6 RAM, 6 pairs | 52.01 → **72.01** | The only row in this comparison with every output hash unchanged. |
| Q6 relaxed sampling, 6 pairs | 69.52 → **86.88** | Both already used RAM. Depth 7, top-k 256, top-p 1 and relaxed acceptance changed 6/6 outputs. Peak Python repetition rose from 5.34% to 9.43%. |
| Q6 routing change, 4 pairs | 65.27 → **117.30** | Four active experts, relaxed acceptance and wider sampling. Only reasoning prefixes. The target computation changed. |
| IQ3 standard target, 30 pairs | 48.48 → **59.03** | Same six prompts across five studies. A different runtime, Q4 draft on GPU 1 and depth 2 won 29/30 comparisons. All 30 text hashes changed. |
| IQ3 smaller lookup, 6 pairs | 49.31 → **78.66** | The new combination used an 11.52 GB IQ4_NL table in place of the BF16 table. That changes the model’s inputs. |
| IQ3 routing change, 4 pairs | 45.24 → **112.90** | Four reasoning prompts only. A separate direct Python check exceeded the repeat threshold at 22.67%. |

A change to the draft can alter which random numbers are consumed. Different text alone does not demonstrate worse accuracy. Changing target weights, expert count or the acceptance law gives stronger reasons to be cautious. The [quality report](quality.md) separates these risks from observed test performance.

**Why we rejected 144.44 tokens/s.** A Q4 repack with four active experts reached that pooled rate on two screening prompts. The second output repeated 39.04% of its text windows and failed the 15% check. The two screening inputs also overstated the selected Q6 variant’s speed, at 128.63 tokens/s versus 117.30 on four fresh inputs. [The lab notes](../speed-notes.md#q6-and-lower-precision-experts) keep the failed settings.

## Long context

![Selected retrieval tests show actual input size, allocated window, time to first token and decode speed.](../figures/context.png)

**Allocated slots** reserve storage for the prompt and answer. **Input tokens** count what the model actually read in a request. A 57,344-slot setting and 72 tokens/s on short prompts tell us little about performance after filling the cache.

- An earlier Q6 on-demand test processed 51,053 tokens with F16 KV, then decoded at 52.45 tokens/s. A separate Q8_0 KV configuration processed 100,045 tokens at 42.42 tokens/s after 168.2 seconds to first token. [Q6 retrieval data](../data/q6-context.csv)
- A later Q6 sweep with 114,688 slots and Q8_0 KV had **0/7** successful timed outputs in RAM and **4/8** on demand. All seven RAM loads finished before CUDA reported out of memory. Four failed on-demand requests were missing a count or lost the connection. Those logs cannot identify the cause. [Attempt log](../data/wide-attempts.csv)
- IQ3 with the BF16 table and a Q8_0 draft retrieved keys from **500,016** tokens within a 524,288-slot window. It took **734.8 seconds** to the first token, then produced **25.78 tokens/s**. The first reply left only 651 MiB free on the busier card. [IQ3 prompts and follow-ups](../data/context-turns.csv)

The synthetic retrieval prompts hid three keys at roughly 10%, 50% and 90% of the input. This measures a narrow skill. Repeated edits, codebase navigation and long conversations remain open questions. None of these larger presets is a supported option in the notebook.

## What came from Rhyolite?

[Rhyolite](https://github.com/Nesbesss/rhyolite/tree/33ab33d520c2c3728ef29a911a8374d6ca89655b) supplied the draft vocabulary and ideas for acceptance experiments. The T4 implementation runs llama.cpp. We did not benchmark the native Rhyolite engine on these cards.

In an earlier IQ3 study, shortening the draft vocabulary alone added 0.24%. Probabilistic proposals added 4.47% in a different comparison. A cache of frequently used rows measured −0.44%. Loading Q6’s entire table into RAM was a separate experiment. Those percentages have different controls. [Paired IQ3 timings](../data/paired-speed.json)

The [unpublished DFlash2 change](../patches/README.md) eliminated an unused projection. It reduced isolated draft time by 8.6% and coincided with a 1.1% gain on the last two warm server passes. It stays out of the notebook. In [cycle traces](../data/speed-phases.csv), target verification took much longer than drafting. The copy intervals overlap other phase timings, so adding them again would overcount work.

## Recalculate the numbers

From the repository root, run

```sh
python -m qwen4.scripts.analysis
python -m qwen4.scripts.figures
```

The [analysis](../scripts/analysis.py) computes total generated tokens divided by total seconds, separately for decode and request time. Pairs must match run, prompt hash, problem, seed, budget and actual token count. The repeated IQ3 study counts 30 pair observations on six distinct prompts.

The speed worker requested backend sampling on each completion. The public launcher also enables the server default and checks it on startup. It keeps warm-up disabled for both Q6 profiles, just as in the paired measurements. The optional short example disables reasoning. Use the same prompt, seed and effort when comparing two runs.

The [speed file](../data/speed-steps.csv) has 927 rows. Removing 25 warm-ups leaves **902 timed generations** containing **1,518,724 tokens**. Workers marked 848 usable before pairing. The other 54 stay in the data. A quick check can reject missing code, malformed text, repetition or an incomplete timing. It cannot certify a correct answer. See the [experiment log](../speed-notes.md#what-counts-as-a-gain) and [quality methods](quality.md).
