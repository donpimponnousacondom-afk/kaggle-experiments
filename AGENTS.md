# Working in Kaggle experiments

This repository publishes measured experiments. Start with the experiment’s README. Keep each future experiment in its own directory, with its runnable entry point near the top. Add a link from the root README.

## Keep the evidence useful

- Label the model revision, quantization, draft, accelerator count, context allocation, actual prompt length, output allowance, seed and sampler. Mark any change to the target, routing, acceptance rule or test set.
- Record failures, exclusions and warm-ups separately. Retain the original data when adding later runs. Use total output tokens divided by total decode seconds for pooled throughput. Report wall time, prompt processing and startup separately.
- Match prompts and seeds within a comparison. Never compound gains from different experiments. Distinguish a matching output hash, a syntax check, a retrieval pass and a graded solution.
- Regenerate figures from the published tables. Include units, sample sizes and a meaningful caption. Make the conclusions readable without color. Keep the instability warning until repeated testing justifies changing it.

## Store the large files on Kaggle

- Reuse available private Kaggle storage while quota permits. Save small results, configurations and notebooks in private versioned outputs or Datasets. Store reusable model shards in private Kaggle Models or Datasets. Record the upstream revision, shard names, sizes and digests.
- Check mounted inputs first. Verify the saved version and hashes before counting it as restorable. Transfer large files directly between the original source and the Kaggle worker. Keep model weights, server archives and large caches off the local machine and out of Git.
- Use Kaggle Secrets for credentials. Keep personal paths, account-specific resources, notebook outputs, private prompts, model replies, private logs and hidden test cases out of the public tree. Never upload an executable or a model automatically from a public notebook.
- Save results incrementally. A running kernel, a live endpoint and the worker filesystem are temporary. Stop only the sessions you own. Check current quota before a new GPU run and set a time limit consistent with the task.

## Qwen4 development

Edit `qwen4/src/` and `qwen4/scripts/make_notebook.py`. Treat the notebook and charts as generated files. Keep the notebook’s listener on loopback and validate the model and draft separately. Leave research patches disabled in the default configuration.

From the repository root, in a Python 3.12 environment with [development dependencies](qwen4/requirements-dev.txt) and Cairo installed, run

```sh
python qwen4/scripts/make_notebook.py
python -m qwen4.scripts.analysis
python -m qwen4.scripts.figures
python -m pytest -q
python qwen4/scripts/make_notebook.py --check
ruff check .
```

The offline tests use tiny fixtures and simulated requests. [Patch checks](qwen4/patches/README.md) fetch source archives when needed. Neither path requires GPU time or model weights. Publish only the evidence each check actually supports.
