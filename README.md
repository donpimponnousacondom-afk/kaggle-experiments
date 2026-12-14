# What this is? This goes from 52.01 TPS to 72.01 TPS, may the code be with you!

Qwen4-35B-A3B on **two Kaggle Tesla T4s**. TPS means output tokens per second during decoding. Both runs used Q6 with DFlash2, the same six prompts and the same seeds.

## Kaggle experiments · 01 / Qwen4

[**Download the notebook**](https://github.com/donpimponnousacondom-afk/kaggle-experiments/releases/download/qwen4-t4-v0.1.0/Qwen4-T4.ipynb) · [Setup and troubleshooting](qwen4/README.md) · [Quality checks](qwen4/docs/quality.md) · [All measurements](qwen4/data/README.md)

> [!WARNING]
> **Experimental.** The weekly GPU allowance limited testing. Expect long startup, possible out-of-memory errors and incomplete answers. Sustained stability and coding-quality parity with the original model remain unverified.

Keeping Qwen4’s **21.76 GB n-gram table in host RAM** raised pooled decode speed from **52.01 to 72.01 tokens/s** on six short, matched prompts. The generated text matched byte for byte on all six. GPU clocks also rose, so the **38.4%** improvement describes this run as a whole.

![Six before-and-after pairs for Q6 on two T4s. All six were faster in RAM and had matching output hashes.](qwen4/figures/q6-pairs.png)

### Try it

1. Download [Qwen4-T4.ipynb](https://github.com/donpimponnousacondom-afk/kaggle-experiments/releases/download/qwen4-t4-v0.1.0/Qwen4-T4.ipynb) and import it into a **private** Kaggle notebook.
2. Select **GPU T4 ×2**, enable Internet and run all cells. The first run downloads **50.95 GB** of target weights to Kaggle. Allow about **25 GB of available host RAM** and **60 GB of scratch space**.
3. Edit the question in **Try it**. Close the server and stop the Kaggle session when you are done.

The notebook is self-contained. No checkout or private account inputs are required. [Build once on CPU and reuse the output](qwen4/README.md#save-gpu-time) to spend fewer GPU minutes on setup.

### What else did we try?

We timed **902 generations** across **27 speed studies**, including failed checks. Each comparison below uses its own baseline. The gains do not add up.

![Measured decode speed across six independent Q6 and IQ3 comparisons. Coral bars use fewer experts and change the target model.](qwen4/figures/speed-comparisons.png)

The **117.30 tokens/s** Q6 result used four active experts instead of eight and relaxed the acceptance rule. All four outputs changed. The notebook keeps eight experts and standard verification. The [earlier 15/20 LiveCodeBench result](qwen4/docs/quality.md) belongs to **plain Q6**.

| Explore | What you’ll find |
|---|---|
| [Speed explorer](https://github.com/donpimponnousacondom-afk/kaggle-experiments/releases/download/qwen4-t4-v0.1.0/speed.html) | Download and open offline to filter the 27 studies by workload and timing method. |
| [Results explorer](https://github.com/donpimponnousacondom-afk/kaggle-experiments/releases/download/qwen4-t4-v0.1.0/results.html) | Earlier coding, context, draft and fidelity tests. |
| [Experiment log](qwen4/speed-notes.md) | Matched prompts, selection runs, rejected settings, GPU clocks and timing breakdowns. |
| [Replay the six prompts](qwen4/docs/replay.md) | An optional timing script that checks each input against the original hash. |
| [Release validation](qwen4/docs/validation.md) | What ran on Kaggle, where the runtime differs and which GPU checks are still missing. |
| [Long context](qwen4/docs/results.md#long-context) | How Q6 handled 100K input and how long IQ3 took to read 500K. |
| [llama.cpp changes](qwen4/patches/README.md) | The unpublished DFlash2 optimization, CPU fixtures, CUDA timing harness and research patches. |

**License** · [MIT](LICENSE) for original code and documentation. [Third-party notices](qwen4/NOTICE.md) cover upstream work. Model weights, compiled libraries and benchmark problems are excluded.
