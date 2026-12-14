"""Pinned, public downloads. Large files remain on the Kaggle worker."""

import hashlib
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

# Keep the release tag and archive checksums together. The GPU plugins must
# match the source build's GGML ABI.
TAG = "b13171"
SOURCE = (
    "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/refs/tags/b13171",
    "87436fb8d5c089eb4949cb6cc5374108dfb30617b9f57cf4f886295cc4133499",
)
CAPTURE = (
    "https://github.com/ggml-org/llama.cpp/compare/"
    "78ab1ed222410777bc1431254de47f2fae04428f...a659fb2e6456dc0390f723425e8516f10fdd5a1f.diff",
    "adc08ec55bb0f0dfd05050956b47b7ce20d05c0c64a3b9421c6e72254d81e9b9",
)
CUDA = {
    "llama-b13171-bin-ubuntu-cuda-12.8-x64.tar.gz": "cf3216ad10c759152cefae78fd99ed06c3463a0fbe0ca90d03acf237cf666742",
    "cudart-llama-b13171-bin-ubuntu-cuda-12.8-x64.tar.gz": "ae71fc04fd352174d58f64280ffec8fef0b082e78abab54cf32b711581878699",
}
VOCAB = (
    "https://raw.githubusercontent.com/Nesbesss/rhyolite/"
    "33ab33d520c2c3728ef29a911a8374d6ca89655b/data/draft-vocab/qwen4-mtp.txt",
    "f40cfdb0e0873ce980a9147108585155dc03e46e087da2bd78d6605af1ac93cc",
)
HF = "https://huggingface.co/"
Q6_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
Q6_REV = "3260a77d6f04ad2a5b227b1915b6a1d148140fad"
Q6_URL = f"{HF}{Q6_REPO}/resolve/{Q6_REV}/"
TARGETS = (
    (
        "Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf",
        29_186_981_984,
        "7a514ffeccea084e8e3713aac9b63f0df1d14c39b2aa806b845ae2645d4d550a",
    ),
    (
        "Qwen4-35B-A3B-UD-Q6_K-00002-of-00002.gguf",
        21_760_487_616,
        "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e",
    ),
)
DRAFT_URL = Q6_URL + "MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf"
DRAFT_SHA = "6105d5449d575c797247cd624b72fe8c36f5507d371285ce1036a902edb8b4ca"
READY_DRAFT = "dflash-qwen4-q4-base40.gguf"
READY_SHA = "9899c18a2a3b98e8d766004d591324061b285b6b4a495aae797027703cc8fada"

# The *draft* uses rows from this Q6_K tensor. The Q6 target has its own,
# different Q8_0 output head. Never replace the target's weights.
HEAD_FILE = "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
HEAD_URL = (
    HF + "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/"
    "5ad37d0645bfce69cab202c1077fad1243e25bed/" + HEAD_FILE
)
HEAD_OFFSET, HEAD_BYTES, HEAD_SOURCE_SIZE = 11_006_752, 417_177_600, 15_537_914_144
HEAD_SHA = "3aca187e11ae144e062f7de1a8873b18e18b39c28a31427256e4f8aeafaccdb1"
CHUNK = 8 << 20


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verified(path, expected, size=None):
    f = Path(path)
    return f.is_file() and (size is None or f.stat().st_size == size) and sha(f) == expected


def fetch(url, dest, expected, size=None, *, span=None):
    """Resume a partial transfer. Validate byte ranges and the finished hash."""
    dest = Path(dest)
    if dest.exists():
        if verified(dest, expected, size):
            return dest
        raise ValueError(
            f"{dest.name} is present but failed verification. Move it aside first."
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".part")
    if span is not None:
        start, total = span
        if not size or start < 0 or start + size > total:
            raise ValueError("Invalid source range")
    for attempt in range(5):
        offset = partial.stat().st_size if partial.is_file() else 0
        if size and offset == size and verified(partial, expected, size):
            return partial.replace(dest)
        if not size or offset >= size:
            partial.unlink(missing_ok=True)
            offset = 0
        headers = {"Accept-Encoding": "identity"}
        if span is not None:
            headers["Range"] = f"bytes={start + offset}-{start + size - 1}"
        elif offset:
            headers["Range"] = f"bytes={offset}-{size - 1}"
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(25, 150)) as r:
                if r.status_code not in (200, 206):
                    raise OSError(f"HTTP {r.status_code}")
                if span is not None:
                    want = f"bytes {start + offset}-{start + size - 1}/{total}"
                    if r.status_code != 206 or r.headers.get("Content-Range") != want:
                        raise ValueError(
                            "Server did not return the pinned range. Attach " + HEAD_FILE
                        )
                elif r.status_code == 206:
                    if (
                        not size
                        or r.headers.get("Content-Range")
                        != f"bytes {offset}-{size - 1}/{size}"
                    ):
                        raise ValueError(f"Incorrect partial response for {dest.name}")
                else:
                    offset = 0
                written = offset
                tick = time.monotonic()
                with partial.open("ab" if offset else "wb") as stream:
                    for part in r.iter_content(CHUNK):
                        written += len(part)
                        if size and written > size:
                            raise ValueError("Response exceeds the expected length")
                        stream.write(part)
                        if time.monotonic() - tick > 40:
                            print(f"{dest.name}  {written / 1e9:.2f} GB", flush=True)
                            tick = time.monotonic()
                if size and written != size:
                    raise OSError("Truncated transfer")
            if not verified(partial, expected, size):
                partial.unlink(missing_ok=True)
                raise ValueError(
                    f"SHA-256 mismatch for {dest.name}. Check the pinned version."
                )
            return partial.replace(dest)
        except (requests.RequestException, OSError) as exc:
            if attempt == 4 or getattr(exc, "errno", None) == 28:
                raise RuntimeError(
                    f"Could not fetch {dest.name}. Check Internet, scratch space and input pins."
                ) from None
            print(f"Retrying {dest.name} ({attempt + 1}/4)", flush=True)
            time.sleep(2**attempt)


def read_head(work, inputs):
    """Read the head from a mount or fetch one HTTP range, never the entire shard."""
    path = work / "proposal-head.q6k"
    if verified(path, HEAD_SHA, HEAD_BYTES):
        return path
    for f in inputs.rglob(HEAD_FILE):
        if f.stat().st_size != HEAD_SOURCE_SIZE:
            continue
        with f.open("rb") as src, path.open("wb") as dst:
            src.seek(HEAD_OFFSET)
            remaining = HEAD_BYTES
            while remaining:
                block = src.read(min(CHUNK, remaining))
                if not block:
                    break
                remaining -= len(block)
                dst.write(block)
        if verified(path, HEAD_SHA, HEAD_BYTES):
            return path
        path.unlink()
        raise ValueError("Mounted IQ3 output matrix differs from the tested head")
    return fetch(HEAD_URL, path, HEAD_SHA, HEAD_BYTES, span=(HEAD_OFFSET, HEAD_SOURCE_SIZE))


def prepare_weights(cache, inputs):
    """Verify cached files, prefer Kaggle inputs, download only missing Q6 shards."""
    directory = cache / Q6_REV
    directory.mkdir(parents=True, exist_ok=True)
    needed = 0
    for name, size, _ in TARGETS:
        dst = directory / name
        if dst.exists():
            continue
        # A partial HTTP transfer can be resumed. A fresh copy from a mounted
        # input needs the full space, even if an old .part file also exists.
        partial = directory / (name + ".part")
        resume = partial.stat().st_size if partial.is_file() else 0
        if resume >= size or (resume and next(inputs.rglob(name), None) is not None):
            resume = 0
        needed += size - resume
    if shutil.disk_usage(directory).free < needed + (4 << 30):
        raise RuntimeError(f"Need {(needed + (4 << 30)) / 1e9:.1f} GB of free scratch space.")

    def prepare_one(item):
        name, size, expected = item
        dst = directory / name
        if dst.exists():
            if not verified(dst, expected, size):
                raise ValueError(
                    f"Invalid cached copy of {name}. Remove the bad file and retry."
                )
            print("Reusing verified", name, flush=True)
            return dst
        source = next(inputs.rglob(name), None)
        if source is None:
            print("Downloading to Kaggle", name, flush=True)
            return fetch(Q6_URL + "UD-Q6_K/" + name, dst, expected, size)
        print("Staging from a mounted input", name, flush=True)
        if source.stat().st_size != size:
            raise ValueError(f"Wrong size for mounted {name}")
        tmp = dst.with_suffix(".copying")
        h = hashlib.sha256()
        with source.open("rb") as src, tmp.open("wb") as out:
            while chunk := src.read(CHUNK):
                h.update(chunk)
                out.write(chunk)
        if tmp.stat().st_size != size or h.hexdigest() != expected:
            tmp.unlink(missing_ok=True)
            raise ValueError(f"Invalid mounted weights for {name}")
        return tmp.replace(dst)

    with ThreadPoolExecutor(max_workers=2) as pool:
        shards = list(pool.map(prepare_one, TARGETS))
    return shards[0]
