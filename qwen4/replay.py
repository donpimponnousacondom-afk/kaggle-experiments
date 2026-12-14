"""Optional six-prompt timing replay for a running Qwen4-T4 notebook.

Fetch only pinned public sources. Never run model-generated code or deserialize
benchmark tests. Save timings and digests only. See docs/replay.md.
"""

import ast
import hashlib
import io
import json
import re
import time
from pathlib import Path
from urllib.request import Request, urlopen

import requests

QUESTIONS = (
    "https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/"
    "0fe84c3912ea0c4d4a78037083943e8f0c4dd505/test6.jsonl",
    "bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5",
    134_303_240,
)
FORMAT = (
    "https://raw.githubusercontent.com/LiveCodeBench/LiveCodeBench/"
    "28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24/lcb_runner/prompts/code_generation.py",
    "7f360dc01016c277e10c70959f46efe27b37c1d2c4ef72b077f93f348b3fd826",
    500_000,
)
# Each row contains an ID and prompt digest, plus the reference completion digest
# for each of the six measured prompts. Index 2 is a separate warm-up.
CASES = {
    1: (
        "abc400_c",
        "ae9eeb0a3536954f086954a716d17bcea5afe80e8a8f43ff9c873b18c0020d67",
        "8aaf84820dd2077326d26fe4a888c6153e92cd3dea8ce936d0dee8054d31dea5",
    ),
    8: (
        "3771",
        "a40fa870fed9d40be55f97a4b17dbd487d55e6849ed7d827c201782e01b56185",
        "7a8e370fd708674b27e91896b27244bcea9cfb20d6bcfddc0f1a63492dbca301",
    ),
    12: (
        "arc193_b",
        "b29a37795309adce868bc72a8e5ad49ae3d902c944e294f5c6d1401a00b42de5",
        "d5b025c53f56d38ec6ab42026af3110bf6f4515d2471eb6340eb6829a4ae5188",
    ),
    16: (
        "abc390_f",
        "5e0b2fea655769234a46bf0b82705819beb0a83a2da6028eedc79f1278fbdf66",
        "d881430f83534bdf47a3f782a75948d378a2ffb983b2eb43dbda72d38deb2230",
    ),
    20: (
        "module-intervals",
        "950f523870a9066799b99d56f0ed511e6c10f12fb242bc6a5d895ed113949241",
        "24737801c3f2131baf5225ec21cbb92d89fefb696b7de9a4a508f778d3c45878",
    ),
    21: (
        "module-tables",
        "3eecf7728248c2e5f0776a1902a055287fc08ab2624619a04cab347ce3b65b7e",
        "5df7b5fd4a809abc73b6810c993e1a8d5876bd4f0c39313f9adc23baf811905e",
    ),
    2: ("3795", "e2ccca1e063b8cf14cebfec4fbc0fd1a60d737191207c2f650e15d0598ed3b85", None),
}


def get_source(url, expected, ceiling):
    buf = io.BytesIO()
    checksum = hashlib.sha256()
    with requests.get(url, timeout=(20, 120), stream=True) as response:
        response.raise_for_status()
        for block in response.iter_content(1 << 20):
            if buf.tell() + len(block) > ceiling:
                raise ValueError("Unexpected upstream file size")
            checksum.update(block)
            buf.write(block)
    if checksum.hexdigest() != expected:
        raise ValueError("Unexpected upstream digest")
    buf.seek(0)
    return buf


def template_strings(source):
    """Read three literals from the pinned MIT-licensed LiveCodeBench formatter."""
    keys = {
        "SYSTEM_MESSAGE_GENERIC",
        "FORMATTING_MESSAGE_WITH_STARTER_CODE",
        "FORMATTING_WITHOUT_STARTER_CODE",
    }
    node = next(
        n
        for n in ast.parse(source).body
        if isinstance(n, ast.ClassDef) and n.name == "PromptConstants"
    )
    values = {}
    for line in node.body:
        if not isinstance(line, ast.Assign) or not isinstance(line.targets[0], ast.Name):
            continue
        key = line.targets[0].id
        if key in keys:
            v = line.value
            if isinstance(v, ast.JoinedStr) and len(v.values) == 1:
                v = v.values[0]
            if not isinstance(v, ast.Constant) or not isinstance(v.value, str):
                raise ValueError("Expected plain prompt strings")
            values[key] = v.value
    if set(values) != keys:
        raise ValueError("Unexpected formatter")
    return values


def messages_for(row, template):
    # Corresponds to get_generic_question_template_answer in the pinned runner.
    starter = row.get("starter_code")
    formatting = template[
        "FORMATTING_MESSAGE_WITH_STARTER_CODE"
        if starter
        else "FORMATTING_WITHOUT_STARTER_CODE"
    ]
    code = starter or "# YOUR CODE HERE"
    question = row["question_content"]
    content = (
        f"### Question:\n{question}\n\n### Format: {formatting}\n"
        f"```python\n{code}\n```\n\n### Answer: (use the provided format with backticks)\n\n"
    )
    return [
        {"role": "system", "content": template["SYSTEM_MESSAGE_GENERIC"]},
        {"role": "user", "content": content},
    ]


def writing_task(i):
    specs = [
        (
            "intervals",
            "Use half-open integer intervals (start, stop). Reject negative durations. "
            "Provide normalize, coalesce, clip, complement, subtract, intersect, "
            "coverage_length, overlapping_pairs, max_concurrency, longest_gap, "
            "next_available and group_by_resource. Handle empty inputs, adjacent "
            "intervals, duplicates, zero durations and simultaneous changes.",
        ),
        (
            "tables",
            "Work on sequences of dictionaries with string keys and scalar values. "
            "Provide project, rename_columns, drop_empty_rows, where_equal, "
            "distinct_by, group_by, stable_sort, left_join, aggregate_counts, "
            "pivot_counts, running_totals and export_csv. Preserve order when it matters. "
            "Handle missing columns, None values, duplicate keys and empty tables explicitly.",
        ),
    ]
    name, spec = specs[i - 20]
    content = (
        "Write a complete Python 3.11 module using only the standard library. "
        + spec
        + " Use type hints and docstrings including one small doctest per function. "
        "Include unittest cases covering boundary conditions for each function at the end. "
        "Provide only Python code with no markdown fence or commentary. Start with the necessary imports."
    )
    return dict(id="module-" + name, messages=[dict(role="user", content=content)])


def prompt_digest(messages):
    return hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest()


def prepare():
    """Fetch the v6 file in memory. Keep four questions and one warm-up only."""
    with get_source(*FORMAT) as text:
        template = template_strings(text.read())
    tasks = {i: writing_task(i)["messages"] for i in (20, 21)}
    wanted = {name: i for i, (name, _, _) in CASES.items() if i < 20}
    with get_source(*QUESTIONS) as data:
        for line in data:
            row = json.loads(line)
            if str(row["question_id"]) in wanted:
                i = wanted[str(row["question_id"])]
                tasks[i] = messages_for(row, template)
    if set(tasks) != set(CASES):
        raise ValueError("Missing benchmark questions")
    for i, messages in tasks.items():
        if prompt_digest(messages) != CASES[i][1]:
            raise ValueError(f"Prompt differs for {CASES[i][0]}")
    return tasks


def _stream(base, messages, seed, budget, effort):
    if not re.fullmatch(r"http://127\.0\.0\.1:\d+/v1", base):
        raise ValueError("Expected the notebook's local server")
    body = dict(
        messages=messages,
        stream=True,
        stream_options=dict(include_usage=True),
        timings_per_token=True,
        cache_prompt=False,
        max_tokens=budget,
        temperature=1.0,
        top_p=0.95,
        top_k=20,
        min_p=0.0,
        presence_penalty=0.0,
        repeat_penalty=1.0,
        seed=seed,
        backend_sampling=True,
        reasoning_effort=effort,
    )
    request = Request(
        base + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    pieces = {"reasoning_content": [], "content": []}
    timing = {}
    finish = None
    started = time.monotonic()
    with urlopen(request, timeout=420) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            if line[6:].strip() == b"[DONE]":
                break
            item = json.loads(line[6:])
            if "error" in item:
                raise RuntimeError("The server reported a streaming error")
            timing = item.get("timings") or timing
            for choice in item.get("choices", []):
                finish = choice.get("finish_reason") or finish
                delta = choice.get("delta") or {}
                for name, store in pieces.items():
                    if delta.get(name):
                        store.append(delta[name])
    elapsed = time.monotonic() - started
    text = "".join(pieces["reasoning_content"] + pieces["content"])
    if not text or not timing.get("predicted_n") or not timing.get("predicted_ms"):
        raise ValueError("Missing text or server timing")
    return dict(
        seed=seed,
        limit=budget,
        tokens=timing["predicted_n"],
        seconds=timing["predicted_ms"] / 1000,
        elapsed=elapsed,
        digest=hashlib.sha256(text.encode()).hexdigest(),
        finish=finish,
        proposed=timing.get("draft_n", 0),
    )


def _profile(session):
    if session.proc is None or session.proc.poll() is not None:
        raise RuntimeError("Launch the server first")
    args = session.proc.args

    def arg(key):
        return args[args.index(key) + 1]

    if (
        arg("-c") != "57344"
        or arg("--spec-draft-n-max") != "3"
        or arg("--spec-type") != "draft-dflash2"
    ):
        raise ValueError("Expected the Q6 notebook settings")
    return {("none", "off"): "q6-ram", ("mmap", "on"): "q6"}[
        arg("--load-mode"), arg("--lazy-mode")
    ]


def measure(session, tasks=None, directory="/kaggle/working"):
    """Warm the server, time six requests and persist only a small private record."""
    profile = _profile(session)
    tasks = prepare() if tasks is None else tasks
    for i, (_, expected, _) in CASES.items():
        if prompt_digest(tasks[i]) != expected:
            raise ValueError(f"Wrong prompt {i}")
    path = Path(directory) / f"replay-{profile}-{time.time_ns()}.jsonl"
    print("Saving timing records to", path, flush=True)
    records = []
    order = [1, 8, 20, 12, 16, 21]
    if profile == "q6-ram":
        order.reverse()
    with path.open("x", encoding="utf-8") as output:
        print("Warming up", profile, flush=True)
        _stream(session.base_url, tasks[2], 42, 1280, "xhigh")
        for i in order:
            name, question, reference = CASES[i]
            writing = i >= 20
            result = _stream(
                session.base_url,
                tasks[i],
                20261211 + i,
                1536 if writing else 1472,
                "off" if writing else "xhigh",
            )
            result.update(
                profile=profile,
                problem=name,
                prompt_sha=question,
                tps=result["tokens"] / result["seconds"],
                same_as_archive=result["digest"] == reference,
            )
            records.append(result)
            print(json.dumps(result), file=output, flush=True)
            print(
                f"{name:18s} {result['tokens']:4d} tokens · {result['tps']:6.2f} t/s",
                flush=True,
            )
    print("Pooled decode", round(_rate(records), 2), "tokens/s")
    return records


def _rate(records):
    return sum(r["tokens"] for r in records) / sum(r["seconds"] for r in records)


def compare(first, second):
    """Reject early stops and unequal pairs. Never silently discard a failed row."""
    by_mode = {}
    for group in (first, second):
        if len(group) != 6 or len({r["profile"] for r in group}) != 1:
            raise ValueError("Need one complete group per profile")
        by_mode[group[0]["profile"]] = {r["problem"]: r for r in group}
    if set(by_mode) != {"q6", "q6-ram"}:
        raise ValueError("Run both profiles")
    same = 0
    for i, (name, prompt, _) in CASES.items():
        if i == 2:
            continue
        left, right = [by_mode[p].get(name) for p in ("q6", "q6-ram")]
        budget = 1536 if i >= 20 else 1472
        for r in (left, right):
            if (
                not r
                or r["prompt_sha"] != prompt
                or r["seed"] != 20261211 + i
                or r["tokens"] != budget
                or r["limit"] != budget
                or r["proposed"] <= 0
                or r["seconds"] <= 0
                or r["finish"] != "length"
            ):
                raise ValueError(f"Incomplete or mismatched replay for {name}")
        same += left["digest"] == right["digest"]
    a, b = (_rate(by_mode[key].values()) for key in ("q6", "q6-ram"))
    return dict(
        on_demand_tps=a, ram_tps=b, gain_pct=100 * (b / a - 1), matching_outputs=same, pairs=6
    )
