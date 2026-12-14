import io
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from qwen4 import replay
from qwen4.scripts.analysis import compare, rows


def groups():
    matched = compare(rows("speed-steps"), ["ram-q6"])
    return [
        [
            dict(
                problem=r["problem"],
                profile=profile,
                prompt_sha=r["prompt_sha"],
                seed=int(r["seed"]),
                tokens=int(r["tokens"]),
                limit=int(r["limit"]),
                seconds=float(r["seconds"]),
                finish=r["completion"],
                proposed=int(r["draft"]),
                digest=r["digest"],
            )
            for r in items
        ]
        for profile, items in (("q6", matched.before), ("q6-ram", matched.after))
    ]


def test_replay_matches_archive():
    for i in [20, 21]:
        task = replay.writing_task(i)
        assert replay.prompt_digest(task["messages"]) == replay.CASES[i][1]
    a, b = groups()
    for r in a:
        assert replay.CASES[r["seed"] - 20261211] == (
            r["problem"],
            r["prompt_sha"],
            r["digest"],
        )
    result = replay.compare(b, a)
    assert round(result["gain_pct"], 1) == 38.4
    assert result["matching_outputs"] == 6
    b[0]["digest"] = "other"
    assert replay.compare(a, b)["matching_outputs"] == 5


@pytest.mark.parametrize(
    "change",
    [
        {"seed": 0},
        {"limit": 24},
        {"tokens": 2},
        {"proposed": 0},
        {"finish": "stop"},
        {"prompt_sha": ""},
    ],
)
def test_bad_row_invalidates_pair(change):
    left, right = groups()
    right[1].update(change)
    with pytest.raises(ValueError):
        replay.compare(left, right)


def test_incomplete_group_fails():
    left, right = groups()
    with pytest.raises(ValueError):
        replay.compare(left[:-1], right)
    with pytest.raises(ValueError):
        replay.compare(left, left)


def test_selected_templates_are_never_executed():
    src = """
raise RuntimeError('must never be run')
class PromptConstants:
    SYSTEM_MESSAGE_GENERIC = f"system"
    FORMATTING_MESSAGE_WITH_STARTER_CODE = "code"
    FORMATTING_WITHOUT_STARTER_CODE = "raw"
"""
    template = replay.template_strings(src)
    result = replay.messages_for({"question_content": "sample"}, template)
    assert result[0] == {"role": "system", "content": "system"}
    assert "sample" in result[1]["content"] and "raw" in result[1]["content"]
    with pytest.raises(ValueError):
        replay.template_strings(src.replace('"code"', "str(1)"))


def test_stream_does_not_save_replies(monkeypatch):
    def reply(request, timeout):
        assert json.loads(request.data)["timings_per_token"]
        chunks = [
            {"choices": [{"delta": {"reasoning_content": "think"}}]},
            {"choices": [{"delta": {"content": "visible"}, "finish_reason": "length"}]},
            {"timings": {"predicted_n": 40, "predicted_ms": 500, "draft_n": 41}},
        ]
        return io.BytesIO(
            (
                "".join("data: " + json.dumps(item) + "\n\n" for item in chunks)
                + "data: [DONE]\n"
            ).encode()
        )

    monkeypatch.setattr(replay, "urlopen", reply)
    result = replay._stream("http://127.0.0.1:31084/v1", [], 42, 40, "off")
    assert result["tokens"] == 40 and result["seconds"] == 0.5
    assert result["digest"] == replay.hashlib.sha256(b"thinkvisible").hexdigest()
    assert "think" not in json.dumps(result) and "visible" not in json.dumps(result)
    with pytest.raises(ValueError):
        replay._stream("https://example.com/v1", [], 42, 40, "off")


def test_offline_roundtrip(tmp_path, monkeypatch):
    fixture = {i: [{"role": "user", "content": str(i)}] for i in replay.CASES}
    cases = {
        i: (name, replay.prompt_digest(fixture[i]), "dummy")
        for i, (name, _, _) in replay.CASES.items()
    }
    monkeypatch.setattr(replay, "CASES", cases)

    def stream(base, messages, seed, budget, effort):
        return dict(
            tokens=budget,
            seed=seed,
            limit=budget,
            finish="length",
            proposed=20,
            seconds=15,
            digest="dummy",
        )

    monkeypatch.setattr(replay, "_stream", stream)
    proc = Mock()
    proc.poll.return_value = None
    session = SimpleNamespace(proc=proc, base_url="http://127.0.0.1:31084/v1")
    saved = []
    for load, lazy in (("mmap", "on"), ("none", "off")):
        proc.args = [
            "-c",
            "57344",
            "--spec-draft-n-max",
            "3",
            "--spec-type",
            "draft-dflash2",
            "--load-mode",
            load,
            "--lazy-mode",
            lazy,
        ]
        saved.append(replay.measure(session, fixture, tmp_path))
    assert replay.compare(*saved)["matching_outputs"] == 6
    assert len(list(tmp_path.glob("*.jsonl"))) == 2
    for log in tmp_path.glob("*.jsonl"):
        assert len(log.read_text().splitlines()) == 6
        assert "messages" not in log.read_text()
