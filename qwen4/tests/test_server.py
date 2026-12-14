"""Exercise the launcher without a GPU, a model or a live server."""

import io
import json
import subprocess
from pathlib import Path
from unittest.mock import Mock
from urllib.error import HTTPError

import pytest

from qwen4.src import assets, server


def test_profiles_only_change_loading():
    def args(profile):
        return server.command(Path("bundle"), Path("q6.gguf"), profile, 31111)

    ram = args("q6-ram")
    other = args("q6")
    assert len(ram) == len(other)
    changed = [
        (ram[i - 1], a, b) for i, (a, b) in enumerate(zip(ram, other, strict=True)) if a != b
    ]
    assert changed == [("--load-mode", "none", "mmap"), ("--lazy-mode", "off", "on")]
    opts = {
        "--host": "127.0.0.1",
        "--port": "31111",
        "-c": "57344",
        "-np": "1",
        "-ctk": "f16",
        "-ctv": "f16",
        "-ctkd": "f16",
        "-ctvd": "f16",
        "-devd": "CUDA0",
        "-b": "2048",
        "-ub": "128",
        "-ot": "per_layer_token_embd=CPU",
        "--spec-type": "draft-dflash2",
        "--spec-draft-n-max": "3",
        "--spec-draft-sampling": "probabilistic",
        "-ts": "1,1",
    }
    for key, value in opts.items():
        assert ram[ram.index(key) + 1] == value
    assert "--backend-sampling" in ram and "--no-warmup" in ram
    with pytest.raises(ValueError):
        args("four-experts")


def test_accounting_uses_anonymous_and_shared(tmp_path):
    proc = tmp_path / "proc"
    (proc / "3").mkdir(parents=True)
    stats = proc / "3" / "status"
    size = assets.TARGETS[1][1] // 1024
    stats.write_text(
        f"VmRSS: {size + 5} kB\nRssAnon: 3001 kB\nRssShmem: {size - 3000} kB\nVmSwap: 0 kB"
    )
    server.check_memory(pid=3, proc=proc)
    stats.write_text(f"VmRSS: {size * 2} kB\nRssFile: {size * 2} kB\nVmSwap: 0 kB")
    with pytest.raises(RuntimeError, match="RAM check"):
        server.check_memory(pid=3, proc=proc)
    stats.write_text(f"VmRSS: {size} kB\nRssAnon: {size} kB\nVmSwap: 1 kB")
    with pytest.raises(RuntimeError, match="RAM check"):
        server.check_memory(pid=3, proc=proc)


@pytest.mark.parametrize("version", [1, 2])
def test_cgroup_limits(tmp_path, version):
    proc = tmp_path / "proc"
    proc.mkdir()
    (proc / "meminfo").write_text("MemAvailable: 65000000 kB\n")
    group = tmp_path / "group"
    path = group if version == 2 else group / "memory"
    path.mkdir(parents=True)
    limit = path / ("memory.max" if version == 2 else "memory.limit_in_bytes")
    limit.write_text(str(30 << 30))
    stat = path / "memory.stat"
    kind = "anon" if version == 2 else "rss"
    stat.write_text(f"{kind} 2000000\nfile 24000000000\n")
    server.check_memory(proc=proc, group=group)
    stat.write_text(f"{kind} {8 << 30}\nshmem 1234\n")
    with pytest.raises(RuntimeError, match="PROFILE"):
        server.check_memory(proc=proc, group=group)


def test_device_check_requires_two_unique_t4s(monkeypatch):
    ok = "CUDA0: Tesla T4 (15360 MiB)\nCUDA1: Tesla T4 (15360 MiB)"
    server.check_cards(ok)
    with pytest.raises(RuntimeError):
        server.check_cards(ok.replace("CUDA1", "CUDA0"))
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "Tesla T4\nTesla T4\n")
    server.require_t4s()
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "Tesla T4\n")
    with pytest.raises(RuntimeError):
        server.require_t4s()


def fake_api(payload):
    return io.BytesIO(json.dumps(payload).encode())


def mock_launch(
    monkeypatch, context=57344, backend=True, marker="DFlash target layer input = attn_mix"
):
    proc = Mock(pid=34061)
    proc.poll.return_value = None

    def popen(args, **kw):
        assert args[args.index("--host") + 1] == "127.0.0.1"
        assert kw["env"]["LD_LIBRARY_PATH"].split(":")[0].endswith("/runtime")
        kw["stdout"].write(f"draft-dflash2\nd2t mapping\n{marker}".encode())
        kw["stdout"].flush()
        return proc

    def reply(uri, timeout):
        if uri.endswith("/health"):
            return fake_api({"status": "ok"})
        assert uri.endswith("/props")
        return fake_api(
            {
                "default_generation_settings": {
                    "n_ctx": context,
                    "params": {"backend_sampling": backend},
                }
            }
        )

    monkeypatch.setattr(server, "check_memory", lambda pid=None: None)
    monkeypatch.setattr(
        subprocess, "check_output", lambda *a, **kw: "CUDA0: Tesla T4\n CUDA1: Tesla T4"
    )
    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(server, "urlopen", reply)
    return proc


def test_session_uses_standard_request(monkeypatch, tmp_path, capsys):
    proc = mock_launch(monkeypatch)
    chat = server.ChatSession(tmp_path / "kit", tmp_path / "first", port=0)
    seen = []

    def reply(req, timeout):
        seen.append(json.loads(req.data))
        return fake_api(
            {
                "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
                "usage": {"completion_tokens": 9},
                "timings": {"predicted_per_second": 71.256},
            }
        )

    monkeypatch.setattr(server, "urlopen", reply)
    try:
        assert chat.chat("hi") == "hi"
        assert "71.26 decode" in capsys.readouterr().out
        assert seen[0]["messages"] == [{"role": "user", "content": "hi"}]
        for k, v in server.REQUEST.items():
            assert seen[0][k] == v
        assert seen[0]["temperature"] == 1.0 and seen[0]["reasoning_effort"] == "xhigh"
        chat.complete(
            [{"role": "user", "content": "follow up"}],
            cache_prompt=True,
            max_tokens=20,
            effort="off",
        )
        assert seen[1]["cache_prompt"] is True and seen[1]["max_tokens"] == 20
        assert seen[1]["reasoning_effort"] == "off"
        assert server.REQUEST["cache_prompt"] is False
        with pytest.raises(ValueError):
            chat.complete("test", max_tokens=server.CONTEXT)
    finally:
        chat.close()
    proc.terminate.assert_called_once()
    proc.poll.return_value = 0
    with pytest.raises(RuntimeError, match="closed"):
        chat.chat("test")


@pytest.mark.parametrize(
    "kwargs", [{"context": 8192}, {"backend": False}, {"marker": "wrong"}]
)
def test_incompatible_session_is_terminated(monkeypatch, tmp_path, kwargs):
    proc = mock_launch(monkeypatch, **kwargs)
    with pytest.raises(RuntimeError):
        server.ChatSession(tmp_path / "kit", tmp_path / "model", port=0)
    proc.terminate.assert_called_once()


def test_length_and_http_errors(monkeypatch, tmp_path, capsys):
    mock_launch(monkeypatch)
    chat = server.ChatSession(tmp_path / "kit", tmp_path / "first", port=0)
    try:
        monkeypatch.setattr(
            server,
            "urlopen",
            lambda *a, **kw: fake_api(
                {
                    "choices": [{"message": {"content": None}, "finish_reason": "length"}],
                    "usage": {"completion_tokens": 56},
                }
            ),
        )
        assert chat.chat("problem") == ""
        assert "limit reached" in capsys.readouterr().out

        def broken(*args, **kwargs):
            raise HTTPError("local", 500, "failure", {}, io.BytesIO(b"compute error"))

        monkeypatch.setattr(server, "urlopen", broken)
        with pytest.raises(RuntimeError, match="500.*compute error"):
            chat.complete("test")
    finally:
        chat.close()
