"""Check the model-free patch archive against the original source revisions."""

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

from qwen4.src.assets import SOURCE, fetch
from qwen4.src.build import apply_capture

PATCHES = Path(__file__).resolve().parents[1] / "patches"
SOURCES = {
    "b13171": SOURCE,
    "fast": (
        "https://codeload.github.com/potto007/llama.cpp/tar.gz/8e0ada4d3a1fd96d24d327634b6e03d0172760a8",
        "402e248ddb02d1aa24e56e3593eb945ad0ce2c3eb838ff6432918a64a82b66c7",
    ),
    "anchor": (
        "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/8ea3a8cca4b68d767486c86d16d291d6884ffcd3",
        "7d0c06824c0735f2d4bc701995274667e49d01608db83c3ac53fd378aa4ae044",
    ),
}
GROUPS = {
    "anchor": ["dflash2-skip-anchor"],
    "fast": ["h2d-device", "lab/lab-fast", "lab/live-fast", "lab/pace-fast"],
    "b13171": [
        "lab/cross",
        "lab/glu",
        "lab/lookup",
        "lab/router",
        "lab/transfer",
    ],
    "capture": [
        "dflash2-skip-anchor",
        "lab/compact-draft",
        "lab/draft-cache",
        "lab/hc",
        "lab/lab-stock",
        "lab/live-stock",
        "lab/multi-anchor-prototype",
        "lab/pace-stock",
        "lab/phases",
        "lab/ple-t4",
        "lab/sampler",
    ],
}


def check_single(base, group):
    for name in GROUPS[group]:
        patch = PATCHES / (name + ".patch")
        subprocess.run(
            ["git", "apply", "--check", patch],
            check=True,
            cwd=base,
            env=dict(os.environ, GIT_CEILING_DIRECTORIES=str(base.parent.resolve())),
        )
        print(f"OK  {group:8}  {name}")


def check_all(tmp, archives):
    for group, (url, digest) in SOURCES.items():
        path = fetch(url, archives / f"{group}.tar.gz", digest)
        source = tmp / group
        source.mkdir()
        subprocess.run(["tar", "-xzf", path, "--strip-components=1", "-C", source], check=True)
        check_single(source, group)
        if group == "b13171":
            apply_capture(source, PATCHES / "qwen4-dflash2-upstream.patch")
            print("OK  b13171    qwen4-dflash2-upstream  (8 file digests)")
            check_single(source, "capture")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, help="Cache verified source tarballs here")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        check_all(Path(work), args.archives or Path(work))
