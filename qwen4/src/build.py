"""Build a baseline-compatible llama.cpp stack and an exact short-vocabulary draft."""

import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np

from .assets import (
    CAPTURE,
    CUDA,
    DRAFT_SHA,
    DRAFT_URL,
    READY_DRAFT,
    READY_SHA,
    SOURCE,
    TAG,
    VOCAB,
    fetch,
    read_head,
    sha,
    verified,
)

KIT_NAME = "qwen4-t4-b13171-kit.tar"
BUILD_ID = "b13171-33695-q4-40282-v1"


def apply_capture(source, patch):
    """Apply the exact feature-capture diff and check all eight resulting files."""
    expected = {
        "common/speculative.cpp": "bdd60b2ae4856c6cacc2bc289e4fe3dac7f2b3c80164a5d3039ef3723749b3c7",
        "src/llama-context.cpp": "4ae18dfe5bf3773fbae7f037210e4c1f194f032b28ddf3e39c70728583cd22bd",
        "src/llama-context.h": "34a011041c0d036504af6ebe0d7d9deeec796d5c0bb000b7a5c662d0e34f7d74",
        "src/llama-cparams.h": "70335d8d1ab8085ef5443034c3e1eb99af73a51f009e1f66fd6bdd6311eef707",
        "src/llama-ext.h": "23e9b8751b25a625b789f08d84acfd961daa6cb705385574b2214c14342db171",
        "src/llama-graph.cpp": "0ac4188532b7e359c9845b9a60eb266c03c48249cd2eb7015263a8a345488587",
        "src/llama-model.cpp": "c33fe7403a4a67a4d252987547f7ddaf11168b5eecadb0090dfa47ef2f28d25f",
        "src/models/qwen4exp.cpp": "8a34a0b307ddd64c77545b446897a0b13066cca8fd2de862bf81cba0d5095136",
    }
    _capture_hunks(source, patch)
    for path, digest in expected.items():
        if not verified(source / path, digest):
            raise RuntimeError(f"Unexpected result of the DFlash2 patch in {path}")


def _capture_hunks(source, patch):
    """The public DFlash2 diff predates one SWA block. Resolve that hunk only."""
    if sha(patch) != CAPTURE[1]:
        raise ValueError("Wrong feature-capture diff")
    result = subprocess.run(
        ["git", "apply", "--reject", str(patch.resolve())],
        cwd=source,
        capture_output=True,
        text=True,
        env=dict(os.environ, GIT_CEILING_DIRECTORIES=str(source.resolve().parent)),
        check=False,
    )
    if result.returncode == 0:
        return
    reject = source / "common/speculative.cpp.rej"
    if list(source.rglob("*.rej")) != [reject]:
        raise ValueError("Unexpected diff conflict. Check the llama.cpp source pin.")
    additions = (
        "\n".join(
            line[1:]
            for line in reject.read_text().splitlines()
            if line.startswith("+") and not line.startswith("+++")
        )
        + "\n"
    )
    if additions.count("llama_set_dflash_layer_inputs(ctx_tgt, model_dft, source);") != 1:
        raise ValueError("Unrecognized rejected hunk")
    path = source / "common/speculative.cpp"
    text = path.read_text()
    start = text.index("    void init(const dflash_options & opt)")
    marker = "        const llama_model * model_dft = llama_get_model(ctx_dft);\n\n"
    idx = text.index(marker, start) + len(marker)
    path.write_text(text[:idx] + additions + "\n" + text[idx:])
    reject.unlink()


def write_draft(source, work, inputs, out):
    """Subset only the draft output rows. Keep the target vocabulary unchanged."""
    sys.path.insert(0, str(source / "gguf-py"))
    try:
        import gguf
    finally:
        sys.path.pop(0)
    if not Path(gguf.__file__).resolve().is_relative_to((source / "gguf-py").resolve()):
        raise RuntimeError("A different gguf was already imported. Restart the notebook.")
    draft = fetch(DRAFT_URL, work / "draft.gguf", DRAFT_SHA, 240_357_440)
    vocab = fetch(VOCAB[0], work / "tokens.txt", VOCAB[1])
    ids = [
        int(x)
        for line in vocab.read_text().splitlines()
        for x in line.partition("#")[0].split()
    ][:40_282]
    if len(set(ids)) != 40_282 or min(ids) < 0 or max(ids) >= 248_320:
        raise ValueError("Invalid draft token IDs")
    mapping = np.array(sorted(ids), dtype=np.int64)
    matrix = np.memmap(
        read_head(work, inputs), mode="r", dtype=np.uint8, shape=(248_320, 1680)
    )
    head = np.ascontiguousarray(matrix[mapping])
    reader = gguf.GGUFReader(draft)
    if reader.get_field("general.architecture").contents() != "dflash":
        raise ValueError("Wrong draft architecture")
    if any(t.name in {"d2t", "output.weight"} for t in reader.tensors):
        raise ValueError("Unexpected draft tensors")
    writer = gguf.GGUFWriter(out, "dflash", endianess=reader.endianess)
    try:
        for field in reader.fields.values():
            if field.name == "general.architecture" or field.name.startswith("GGUF."):
                continue
            if field.name == "general.alignment":
                writer.add_custom_alignment(int(field.contents()))
                continue
            kind = field.types[0]
            sub = field.types[-1] if kind == gguf.GGUFValueType.ARRAY else None
            writer.add_key_value(field.name, field.contents(), kind, sub_type=sub)
        for t in reader.tensors:
            writer.add_tensor(
                t.name,
                t.data,
                raw_dtype=t.tensor_type,
                tensor_endianess=reader.endianess,
            )
        writer.add_tensor("d2t", mapping, raw_dtype=gguf.GGMLQuantizationType.I64)
        writer.add_tensor(
            "output.weight",
            head,
            raw_dtype=gguf.GGMLQuantizationType.Q6_K,
            tensor_endianess=reader.endianess,
        )
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()
    if not verified(out, READY_SHA, 308_353_568):
        raise ValueError("Draft differs from the measured 40,282-row file")
    print("Draft verified", READY_SHA, flush=True)


def runtime_env(runtime):
    """Keep bundled libraries first even after moving the kit to a new worker."""
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("QWEN_LAB_", "QWEN_TEST_T4_"))
    }
    search = [str(runtime), *env.get("LD_LIBRARY_PATH", "").split(os.pathsep)]
    env["LD_LIBRARY_PATH"] = os.pathsep.join(p for p in search if p)
    return env


def build_runtime(src, work, runtime):
    """Compile the patched server on CPU and load the release's CUDA modules."""
    build = work / "build"
    runtime.mkdir()
    log = runtime.parents[2] / "build.log"
    with log.open("wb") as stream:
        for command in [
            [
                "cmake",
                "-S",
                src,
                "-B",
                build,
                "-DCMAKE_BUILD_TYPE=Release",
                "-DBUILD_SHARED_LIBS=ON",
                "-DGGML_BACKEND_DL=ON",
                "-DGGML_NATIVE=OFF",
                "-DGGML_CUDA=OFF",
                "-DLLAMA_BUILD_TESTS=OFF",
                "-DLLAMA_BUILD_EXAMPLES=OFF",
                "-DLLAMA_BUILD_WEBUI=OFF",
            ],
            [
                "cmake",
                "--build",
                build,
                "--target",
                "llama-server",
                "--parallel",
                str(min(4, os.cpu_count() or 1)),
            ],
        ]:
            result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(log.read_text(errors="replace")[-1800:])
    for f in (build / "bin").iterdir():
        if f.name == "llama-server" or ".so" in f.name:
            shutil.copy2(f, runtime / f.name, follow_symlinks=False)
    print("Adding pinned CUDA 12.8 plugins", flush=True)
    release = work / "release"
    release.mkdir()
    for filename, digest in CUDA.items():
        url = f"https://github.com/ggml-org/llama.cpp/releases/download/{TAG}/{filename}"
        archive = fetch(url, work / filename, digest)
        subprocess.run(["tar", "-xzf", archive, "-C", release], check=True)
    for f in (release / f"llama-{TAG}").glob("libggml-cuda.so*"):
        shutil.copy2(f, runtime / f.name, follow_symlinks=False)
    (cudart,) = release.glob("cudart-*")
    for f in cudart.glob("*.so*"):
        shutil.copy2(f, runtime / f.name, follow_symlinks=False)
    shutil.copy2(src / "LICENSE", runtime / "LICENSE")
    if not list(runtime.glob("libggml-cuda.so*")):
        raise RuntimeError("CUDA plugin missing")


def make_kit(work, inputs, kit):
    if shutil.disk_usage(work).free < (9 << 30):
        raise RuntimeError("Need at least 9 GiB of scratch for the build")
    tar = fetch(SOURCE[0], work / "llama.tar.gz", SOURCE[1])
    patch = fetch(CAPTURE[0], work / "capture.diff", CAPTURE[1])
    subprocess.run(["tar", "-xzf", tar, "-C", work], check=True)
    src = work / f"llama.cpp-{TAG}"
    apply_capture(src, patch)
    kit.mkdir()
    print("Preparing the Q4 draft and 40,282 output rows", flush=True)
    write_draft(src, work, inputs, kit / READY_DRAFT)
    print("Compiling llama-server. This can take several minutes.", flush=True)
    build_runtime(src, work, kit / "runtime")
    index = {str(f.relative_to(kit)): sha(f) for f in sorted(kit.rglob("*")) if f.is_file()}
    (kit / "manifest.json").write_text(
        json.dumps({"build": BUILD_ID, "files": index}, indent=2)
    )


def verify_kit(kit):
    meta = json.loads((kit / "manifest.json").read_text())
    if (
        meta["build"] != BUILD_ID
        or meta["files"].get(READY_DRAFT) != READY_SHA
        or "runtime/llama-server" not in meta["files"]
    ):
        raise ValueError("Kit does not match this recipe")
    for name, expected in meta["files"].items():
        path = kit / name
        if not path.resolve().is_relative_to(kit.resolve()) or not verified(path, expected):
            raise ValueError(f"Kit file failed verification: {name}")
    return kit


def probe_kit(kit):
    """Check that the server can load its libraries at its final location."""
    runtime = kit / "runtime"
    result = subprocess.run(
        [runtime / "llama-server", "--help"],
        env=runtime_env(runtime),
        capture_output=True,
        text=True,
        check=False,
        timeout=90,
    )
    text = result.stdout + result.stderr
    expected = ["--backend-sampling", "--spec-draft-n-max", "--spec-draft-sampling"]
    if result.returncode or any(item not in text for item in expected):
        raise RuntimeError(f"Server check failed ({result.returncode})\n{text[-1100:]}")
    print("Verified llama-server and speculative sampling flags.", flush=True)
    return kit


def prepare_kit(cache, inputs, kit_sha=""):
    """Build from pinned public sources or reuse one explicitly trusted archive."""
    cache.mkdir(parents=True, exist_ok=True)
    if kit_sha and (len(kit_sha) != 64 or any(c not in "0123456789abcdef" for c in kit_sha)):
        raise ValueError("Paste the 64 lowercase hex characters printed by your CPU run.")
    target = cache / (kit_sha or BUILD_ID)
    if target.exists():
        return probe_kit(verify_kit(target))
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        work = Path(tmp)
        local = work / "kit"
        if kit_sha:
            src = next((x for x in inputs.rglob(KIT_NAME) if verified(x, kit_sha)), None)
            if src is None:
                raise ValueError("Attach your private build output or clear KIT_SHA256.")
            with tarfile.open(src) as f:
                f.extractall(work, filter="data")
        else:
            # Match the source layout and temporary path length used for the T4
            # measurements. The compiled binaries contain build-path strings.
            with tempfile.TemporaryDirectory(prefix="qwen4-dflash2-") as build_dir:
                make_kit(Path(build_dir), inputs, local)
        verify_kit(local)
        local.rename(target)
    return probe_kit(target)


def save_kit(kit, output):
    """Cache only the server and draft in a private Kaggle notebook output."""
    path = output / KIT_NAME
    tmp = path.with_suffix(".partial")
    with tarfile.open(tmp, "w") as archive:
        archive.add(kit, arcname="kit")
    tmp.replace(path)
    print("Personal build saved. Keep the output private.", flush=True)
    print(f'KIT_SHA256 = "{sha(path)}"', flush=True)
    return path
