"""No test should download model data."""

import hashlib
import json
import tarfile
from types import SimpleNamespace

import pytest

from qwen4.src import assets, build


def digest(b):
    return hashlib.sha256(b).hexdigest()


class Response:
    def __init__(self, content, status=200, span=None):
        self.body = content
        self.status_code = status
        self.headers = {"Content-Range": span}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def iter_content(self, size):
        assert size > 0
        yield self.body


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def blocked(*args, **kwargs):
        pytest.fail("Unexpected network request")

    monkeypatch.setattr(assets.requests, "get", blocked)
    monkeypatch.setattr(assets.time, "sleep", lambda delay: None)


def test_pins():
    assert sum(x[1] for x in assets.TARGETS) == 50_947_469_600
    assert assets.HEAD_BYTES == 248_320 * 1680
    assert assets.HEAD_BYTES + assets.HEAD_OFFSET < assets.HEAD_SOURCE_SIZE
    for url, checksum in [assets.SOURCE, assets.CAPTURE, assets.VOCAB]:
        assert url.startswith("https://")
        assert len(bytes.fromhex(checksum)) == 32


def test_resume_range(monkeypatch, tmp_path):
    out = tmp_path / "head"
    (tmp_path / "head.part").write_bytes(b"abc")

    def get(url, headers, **kwargs):
        assert headers["Range"] == "bytes=13-15"
        assert headers["Accept-Encoding"] == "identity"
        assert kwargs["stream"]
        return Response(b"def", 206, "bytes 13-15/100")

    monkeypatch.setattr(assets.requests, "get", get)
    path = assets.fetch("unused", out, digest(b"abcdef"), 6, span=(10, 100))
    assert path == out
    assert out.read_bytes() == b"abcdef"
    assert not (tmp_path / "head.part").exists()


@pytest.mark.parametrize(
    "response", [Response(b"data"), Response(b"data", 206, "bytes 1-4/100")]
)
def test_ignored_range_is_rejected(monkeypatch, tmp_path, response):
    monkeypatch.setattr(assets.requests, "get", lambda *a, **kw: response)
    with pytest.raises(ValueError, match="pinned range"):
        assets.fetch("unused", tmp_path / "head", digest(b"data"), 4, span=(70, 100))
    assert not list(tmp_path.iterdir())


def test_retry_resumes_incomplete_download(monkeypatch, tmp_path):
    headers = []

    def get(url, **kwargs):
        headers.append(kwargs["headers"].get("Range"))
        if len(headers) == 1:
            return Response(b"first")
        return Response(b"last", 206, "bytes 5-8/9")

    monkeypatch.setattr(assets.requests, "get", get)
    out = assets.fetch("unused", tmp_path / "target", digest(b"firstlast"), 9)
    assert out.read_bytes() == b"firstlast"
    assert headers == [None, "bytes=5-8"]


def test_resume_server_restarts_at_zero(monkeypatch, tmp_path):
    (tmp_path / "target.part").write_bytes(b"x")
    monkeypatch.setattr(assets.requests, "get", lambda *a, **kw: Response(b"complete"))
    out = assets.fetch("unused", tmp_path / "target", digest(b"complete"), 8)
    assert out.read_bytes() == b"complete"


def test_bad_hash_is_not_accepted(monkeypatch, tmp_path):
    monkeypatch.setattr(assets.requests, "get", lambda *a, **kw: Response(b"fake"))
    with pytest.raises(ValueError, match="SHA-256"):
        assets.fetch("unused", tmp_path / "file", digest(b"real"), 4)
    assert not list(tmp_path.iterdir())


def test_reuse_verified_head_range(monkeypatch, tmp_path):
    for name, value in {
        "HEAD_FILE": "donor",
        "HEAD_SOURCE_SIZE": 8,
        "HEAD_OFFSET": 2,
        "HEAD_BYTES": 4,
        "HEAD_SHA": digest(b"cdef"),
    }.items():
        monkeypatch.setattr(assets, name, value)
    mount = tmp_path / "inputs"
    mount.mkdir()
    (mount / "donor").write_bytes(b"abcdefgh")
    assert assets.read_head(tmp_path, mount).read_bytes() == b"cdef"


def test_stage_native_and_reuse(monkeypatch, tmp_path):
    monkeypatch.setattr(
        assets, "TARGETS", (("first", 1, digest(b"x")), ("second", 2, digest(b"yy")))
    )
    monkeypatch.setattr(assets.shutil, "disk_usage", lambda _: SimpleNamespace(free=5 << 30))
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    cache = tmp_path / "cache"
    (inputs / "first").write_bytes(b"x")
    (inputs / "second").write_bytes(b"yy")
    first = assets.prepare_weights(cache, inputs)
    assert first.read_bytes() == b"x"
    assert first.with_name("second").read_bytes() == b"yy"
    (inputs / "first").unlink()
    assert assets.prepare_weights(cache, inputs) == first
    first.write_bytes(b"!")
    with pytest.raises(ValueError, match="Invalid cached"):
        assets.prepare_weights(cache, inputs)


def test_invalid_mounted_shard_fails_closed(monkeypatch, tmp_path):
    monkeypatch.setattr(assets, "TARGETS", (("input", 4, digest(b"safe")),))
    monkeypatch.setattr(assets.shutil, "disk_usage", lambda _: SimpleNamespace(free=5 << 30))
    (tmp_path / "input").write_bytes(b"oops")
    with pytest.raises(ValueError, match="Invalid mounted"):
        assets.prepare_weights(tmp_path / "cache", tmp_path)
    assert not list((tmp_path / "cache").rglob("input"))


def test_disk_space_guard(monkeypatch, tmp_path):
    monkeypatch.setattr(assets.shutil, "disk_usage", lambda _: SimpleNamespace(free=1 << 30))
    with pytest.raises(RuntimeError, match="space"):
        assets.prepare_weights(tmp_path / "out", tmp_path)


def test_mounted_kit_requires_explicit_hash(tmp_path):
    cache = tmp_path / "scratch"
    for bad in ["bad", "G" * 64, "../" + "a" * 61]:
        with pytest.raises(ValueError, match="64 lowercase"):
            build.prepare_kit(cache, tmp_path, bad)
    (tmp_path / build.KIT_NAME).write_bytes(b"no")
    with pytest.raises(ValueError, match="Attach"):
        build.prepare_kit(cache, tmp_path, "f" * 64)


def test_kit_save_and_restore(monkeypatch, tmp_path):
    # A stand-in executable refuses to start without its own library directory.
    kit = tmp_path / "kit"
    runtime = kit / "runtime"
    runtime.mkdir(parents=True)
    (kit / build.READY_DRAFT).write_bytes(b"draft")
    monkeypatch.setattr(build, "READY_SHA", digest(b"draft"))
    exe = runtime / "llama-server"
    exe.write_text(
        '#!/bin/sh\nset -eu\n[ "$1" = --help ]\n[ "\x24{LD_LIBRARY_PATH%%:*}" = "$(dirname "$0")" ]\n'
        "echo --backend-sampling --spec-draft-n-max --spec-draft-sampling\n"
    )
    exe.chmod(0o755)
    index = {str(p.relative_to(kit)): assets.sha(p) for p in (exe, kit / build.READY_DRAFT)}
    (kit / "manifest.json").write_text(json.dumps({"build": build.BUILD_ID, "files": index}))
    output = tmp_path / "out"
    output.mkdir()
    archive = build.save_kit(kit, output)
    key = assets.sha(archive)
    cache = tmp_path / "cache"
    restored = build.prepare_kit(cache, output, key)
    assert restored == cache / key
    assert build.prepare_kit(cache, output, key) == restored
    (restored / build.READY_DRAFT).write_bytes(b"other")
    with pytest.raises(ValueError, match="verification"):
        build.prepare_kit(cache, output, key)


def test_kit_extraction_bounds(tmp_path):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    f = inputs / build.KIT_NAME
    with tarfile.open(f, "w") as archive:
        archive.addfile(tarfile.TarInfo("../outside"))
    with pytest.raises(tarfile.FilterError):
        build.prepare_kit(tmp_path / "cache", inputs, assets.sha(f))
    assert not (tmp_path / "cache/outside").exists()


def test_runtime_env(monkeypatch, tmp_path):
    monkeypatch.setenv("QWEN_LAB_SCHEDULE", "unused")
    monkeypatch.setenv("QWEN_TEST_T4_ARBITRARY", "unused")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/other::")
    env = build.runtime_env(tmp_path)
    assert "QWEN_LAB_SCHEDULE" not in env
    assert "QWEN_TEST_T4_ARBITRARY" not in env
    assert env["LD_LIBRARY_PATH"] == str(tmp_path) + ":/other"
