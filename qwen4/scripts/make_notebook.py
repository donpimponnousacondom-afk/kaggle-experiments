"""Generate a credential-free, single-file Kaggle notebook from the Python modules."""

import argparse
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "Qwen4-T4.ipynb"


def standalone(module):
    """Inline the modules in dependency order. Keep the same line-level source."""
    src = (ROOT / "src" / f"{module}.py").read_text(encoding="utf-8")
    lines = src.splitlines(keepends=True)
    for node in reversed(ast.parse(src).body):
        if isinstance(node, ast.ImportFrom) and node.level:
            if node.module not in ("assets", "build"):
                raise ValueError(f"Unexpected dependency {node.module}")
            del lines[node.lineno - 1 : node.end_lineno]
    return "".join(lines).strip()


def cell(name, text, *, code=False):
    data = {
        "cell_type": "code" if code else "markdown",
        "id": name,
        "metadata": {},
        "source": text.strip().splitlines(keepends=True),
    }
    if code:
        compile(text.strip(), name, "exec")
        data.update(execution_count=None, outputs=[])
    return data


def notebook():
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
        },
        "cells": [
            cell(
                "welcome",
                """
# Qwen4 on two Tesla T4s

**Experimental.** The weekly GPU allowance limited our validation. Expect long startup, possible memory errors and incomplete answers. Quality at long context remains an open question.

1. Import this file into a **private** Kaggle notebook. Enable **Internet** and select **GPU T4 ×2**.
2. Run all cells. No repository checkout, user token or private input is required. The first run builds a patched llama.cpp server and downloads **50.95 GB** of target weights to the Kaggle worker. Allow at least 60 GB of scratch space.
3. Edit the question in **Try it**. End the session when finished to stop using your quota.

The Q6 target uses a 21.76 GB n-gram lookup table in host memory. A smaller draft proposes up to three tokens at a time. The target checks them against its full vocabulary. One sequence shares **57,344 slots** between conversation, reasoning and answer.

[Code, data and limitations](https://github.com/donpimponnousacondom-afk/kaggle-experiments/tree/main/qwen4) · [Software and model credits](https://github.com/donpimponnousacondom-afk/kaggle-experiments/blob/main/qwen4/NOTICE.md)
""",
            ),
            cell(
                "settings",
                """
# Run with both T4s. Choose "q6" for on-demand reads if host RAM is tight.
PROFILE = "q6-ram"
PREPARE_ONLY = False  # True builds a reusable kit on CPU without fetching Q6.
KIT_SHA256 = ""       # Optional. Paste only the digest printed by your own build.
PORT = 31084
""",
                code=True,
            ),
            cell(
                "reuse",
                """
### Optional · save GPU minutes across sessions

* **Build once on CPU.** Set `PREPARE_ONLY = True` with Internet enabled. Save a private version and wait for the output archive and its SHA-256. The archive contains executable code. Use only a build you trust.
* **Reuse it.** Attach that notebook output as an input to a GPU notebook, paste the printed `KIT_SHA256` and set `PREPARE_ONLY = False`. Keep the archive private.
* **Reuse weights.** If you have both [pinned Q6 shards](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q6_K) in a private Kaggle Model or Dataset, attach them under their original names. Each file is verified. Internet can be disabled when all three inputs are present.
""",
            ),
            cell(
                "launch-info",
                """
## Prepare and launch

Run the settings cell above and then this cell, including after a restart. This cell defines all the helpers it needs. It closes the server opened by this notebook before starting another. Model files stay on the worker. They disappear when the session is discarded.
""",
            ),
            cell(
                "launch",
                "\n\n".join(standalone(name) for name in ("assets", "build", "server"))
                + """

# Start the configured session
if not {"PROFILE", "PREPARE_ONLY", "KIT_SHA256", "PORT"}.issubset(globals()):
    raise RuntimeError("Run the settings cell first, then rerun Prepare and launch.")
if not Path("/kaggle/working").is_dir():
    raise RuntimeError("Run this notebook on Kaggle. No model was downloaded.")
if PROFILE not in {"q6-ram", "q6"}:
    raise ValueError("Choose q6-ram or q6.")
if globals().get("session") is not None:
    session.close()
session = None
cache = Path.home() / ".cache" / "qwen4-t4-v1"
inputs = Path("/kaggle/input")
output = Path("/kaggle/working")
if not PREPARE_ONLY:
    require_t4s()
    if PROFILE == "q6-ram":
        check_memory()
kit = prepare_kit(cache, inputs, KIT_SHA256.strip())
if PREPARE_ONLY:
    save_kit(kit, output)
else:
    model = prepare_weights(cache, inputs)
    session = ChatSession(kit, model, PROFILE, PORT)
""",
                code=True,
            ),
            cell(
                "try",
                """
## Try it

This brief example turns reasoning off. The measured reasoning runs used `effort="xhigh"`. The printed decode rate excludes prompt processing and server startup. Short replies can vary considerably in speed.
""",
            ),
            cell(
                "first-chat",
                """
question = "In one sentence, what is a hash table? Give one example."
if "session" not in globals() or (session is None and not globals().get("PREPARE_ONLY")):
    raise RuntimeError("Run the settings cell and finish Prepare and launch before chatting.")
if session is not None:
    print(session.chat(question, effort="off", max_tokens=256))
""",
                code=True,
            ),
            cell(
                "chat-guide",
                """
### Longer answers and follow-ups

Call `session.chat("your prompt", max_tokens=4096)` for the default reasoning settings. Reasoning uses part of that budget. If the answer ends early, check `finish_reason` using `session.complete(...)`. A value of `length` can mean the output allowance was exhausted even though context slots remained.

For a conversation, pass the **full message list** each time. Use `cache_prompt=True` on every turn to request reuse. Keep your inputs and saved outputs private. Inspect generated code before running it.

The OpenAI-compatible endpoint at `session.base_url` listens on this worker's loopback interface. The server stays available for your next cell until you close it.
""",
            ),
            cell(
                "follow-up",
                """
# Optional. Uncomment to try a two-turn conversation.
# history = [{"role": "user", "content": "Explain a trie with two example words."}]
# answer = session.chat(history, cache_prompt=True, max_tokens=2048)
# print(answer)
# history.append({"role": "assistant", "content": answer})
# history.append({"role": "user", "content": "Show just the tree as ASCII."})
# print(session.chat(history, cache_prompt=True, max_tokens=2048))
""",
                code=True,
            ),
            cell(
                "stop-info",
                """
### Finish

Uncomment the last line to release the server's memory. Save any results you need and stop the Kaggle session separately. Closing the server alone leaves the GPU allocation running.
""",
            ),
            cell(
                "stop",
                """
# if session is not None:
#     session.close()
""",
                code=True,
            ),
            cell(
                "credits",
                """
Original notebook code © 2026 Kaggle Experiments contributors, [MIT](https://github.com/donpimponnousacondom-afk/kaggle-experiments/blob/main/LICENSE). External dependencies retain their respective terms. Built with [Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B), [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF), [Rhyolite](https://github.com/Nesbesss/rhyolite) and [llama.cpp](https://github.com/ggml-org/llama.cpp/pull/33695).
""",
            ),
        ],
    }


def serialized():
    return json.dumps(notebook(), ensure_ascii=False, indent=1) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = serialized()
    if args.check:
        if NOTEBOOK.read_text(encoding="utf-8") != data:
            raise SystemExit("Regenerate Qwen4-T4.ipynb with make_notebook.py")
    else:
        NOTEBOOK.write_text(data, encoding="utf-8")
    print(NOTEBOOK.name, len(data.encode()), "bytes")
