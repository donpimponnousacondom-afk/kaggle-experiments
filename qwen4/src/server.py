"""Run a single Qwen4 sequence on two T4s. The HTTP listener stays on loopback."""

import atexit
import json
import socket
import subprocess
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .assets import READY_DRAFT, TARGETS
from .build import runtime_env

CONTEXT = 57_344
REQUEST = {
    "backend_sampling": True,
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repeat_penalty": 1.0,
    "reasoning_effort": "xhigh",
    "cache_prompt": False,
}
SERVER_ENV = {
    "LLAMA_SPEC_EARLY_DRAFT": "0",
    "LLAMA_DFLASH2_HC_MEAN": "0",
    "LLAMA_PLE_POPULATE": "0",
    "GGML_CUDA_GRAPH_OPT": "0",
}


def command(kit, model, profile, port):
    if profile not in ("q6-ram", "q6"):
        raise ValueError("Choose q6-ram or q6.")
    ram = profile == "q6-ram"
    args = [
        str(kit / "runtime/llama-server"),
        "-m",
        str(model),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-c",
        str(CONTEXT),
        "-ngl",
        "all",
        "-sm",
        "layer",
        "-fa",
        "on",
        "-ctk",
        "f16",
        "-ctv",
        "f16",
        "-np",
        "1",
        "-b",
        "2048",
        "-ub",
        "128",
        "-fit",
        "off",
        "--ctx-checkpoints",
        "4",
        "--no-context-shift",
        "--no-warmup",
    ]
    args.extend(
        [
            "--load-mode",
            "none" if ram else "mmap",
            "--lazy-mode",
            "off" if ram else "on",
            "--cache-ram",
            "1024",
            "--jinja",
            "--reasoning-effort",
            "xhigh",
            "--min-p",
            "0",
            "-ot",
            "per_layer_token_embd=CPU",
            "-ts",
            "1,1",
            "-md",
            str(kit / READY_DRAFT),
            "-ngld",
            "all",
            "-devd",
            "CUDA0",
            "--spec-type",
            "draft-dflash2",
            "--spec-draft-n-max",
            "3",
            "--spec-draft-p-min",
            "0",
            "--spec-draft-sampling",
            "probabilistic",
            "-lv",
            "4",
            "-ctkd",
            "f16",
            "-ctvd",
            "f16",
            "--backend-sampling",
        ]
    )
    return args


def memory_numbers(path, unit=1):
    return {
        f[0].rstrip(":"): int(f[1]) * unit
        for f in (line.split() for line in path.read_text().splitlines())
        if len(f) > 1 and f[1].isdigit()
    }


def check_memory(pid=None, proc=Path("/proc"), group=Path("/sys/fs/cgroup")):
    table_size = TARGETS[1][1]
    if pid is not None:
        stats = memory_numbers(proc / str(pid) / "status", 1024)
        anon = stats.get("RssAnon", 0) + stats.get("RssShmem", 0)
        if min(anon, stats.get("VmRSS", 0)) < 0.98 * table_size or stats.get("VmSwap") != 0:
            raise RuntimeError("The direct load failed its RAM check. Try PROFILE='q6'.")
        return
    available = memory_numbers(proc / "meminfo", 1024)["MemAvailable"]
    for limit in (group / "memory.max", group / "memory/memory.limit_in_bytes"):
        if limit.is_file():
            cap = limit.read_text().strip()
            if cap.isdigit():
                stats = memory_numbers(limit.with_name("memory.stat"))
                used = (
                    stats.get("anon", stats.get("rss", 0))
                    + stats.get("shmem", 0)
                    + stats.get("kernel", 0)
                )
                available = min(available, int(cap) - used)
            break
    if available < table_size + 3 * (1 << 30):
        raise RuntimeError(
            f"Only {available / 1e9:.2f} GB of RAM available. "
            "Free ~25 GB or change PROFILE to 'q6' and rerun."
        )


def check_cards(text):
    cards = {line.strip().split(" (", 1)[0] for line in text.splitlines()}
    if not {"CUDA0: Tesla T4", "CUDA1: Tesla T4"}.issubset(cards):
        raise RuntimeError("Select two Tesla T4s in Kaggle. Device listing:\n" + text[-600:])


class ChatSession:
    """One local llama-server process, owned by this notebook."""

    def __init__(self, kit, model, profile="q6-ram", port=31084):
        self.base_url = f"http://127.0.0.1:{port}/v1"
        self.proc = None
        self.log = kit.parent / "qwen4-server.log"
        with socket.socket() as test:
            test.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            test.bind(("127.0.0.1", port))
        args = command(kit, model, profile, port)
        env = runtime_env(kit / "runtime")
        env.update(SERVER_ENV)
        check_cards(
            subprocess.check_output(
                [args[0], "--list-devices"],
                env=env,
                text=True,
                stderr=subprocess.STDOUT,
            )
        )
        if profile == "q6-ram":
            check_memory()
        print(f"Starting {profile} on two T4s. Log: {self.log}", flush=True)
        started = time.monotonic()
        try:
            with self.log.open("wb") as stream:
                self.proc = subprocess.Popen(
                    args, env=env, stdout=stream, stderr=subprocess.STDOUT
                )
            while self.proc.poll() is None and time.monotonic() - started < 900:
                try:
                    with urlopen(self.base_url[:-3] + "/health", timeout=4) as response:
                        json.load(response)
                    with urlopen(self.base_url[:-3] + "/props", timeout=5) as response:
                        settings = json.load(response)["default_generation_settings"]
                except (URLError, TimeoutError):
                    time.sleep(2)
                    continue
                if settings["n_ctx"] != CONTEXT or not settings.get("params", {}).get(
                    "backend_sampling"
                ):
                    raise RuntimeError("Unexpected server context or sampler settings")
                startup = self.log.read_text(errors="replace")
                for tag in (
                    "draft-dflash2",
                    "d2t mapping",
                    "DFlash target layer input = attn_mix",
                ):
                    if tag not in startup:
                        raise RuntimeError(f"Missing startup marker {tag}. Check {self.log}")
                if profile == "q6-ram":
                    check_memory(pid=self.proc.pid)
                print(
                    f"{profile} ready in {time.monotonic() - started:.1f} s at {self.base_url}",
                    flush=True,
                )
                atexit.register(self.close)
                break
            else:
                last = self.log.read_text(errors="replace")[-1200:]
                raise RuntimeError(f"llama-server failed to start. Check {self.log}\n{last}")
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        atexit.unregister(self.close)

    def complete(
        self,
        messages,
        *,
        max_tokens=4096,
        seed=20261211,
        effort="xhigh",
        cache_prompt=False,
    ):
        if self.proc is None or self.proc.poll() is not None:
            raise RuntimeError(
                f"Session is closed. Check {self.log} or restart the launch cell."
            )
        if not 0 < max_tokens < CONTEXT:
            raise ValueError("Leave room for the prompt and the completion.")
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        payload = {
            **REQUEST,
            "messages": messages,
            "max_tokens": max_tokens,
            "seed": seed,
            "reasoning_effort": effort,
            "cache_prompt": cache_prompt,
        }
        req = Request(
            self.base_url + "/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        start = time.monotonic()
        try:
            with urlopen(req, timeout=3600) as response:
                raw = json.load(response)
        except HTTPError as exc:
            detail = exc.read(500).decode(errors="replace")
            raise RuntimeError(f"llama-server HTTP {exc.code}: {detail}") from None
        raw["request_seconds"] = time.monotonic() - start
        return raw

    def chat(self, messages, **options):
        """Return visible text and report server timing. Use complete() for raw JSON."""
        raw = self.complete(messages, **options)
        choice = raw["choices"][0]
        if choice["finish_reason"] == "length":
            print("Output limit reached. Reasoning counts toward max_tokens.")
        timing = raw.get("timings", {})
        n = raw["usage"]["completion_tokens"]
        speed = timing.get("predicted_per_second")
        print(
            f"{n} output tokens in {raw['request_seconds']:.2f} s"
            + (f" · {speed:.2f} decode tokens/s" if speed else "")
        )
        return choice["message"].get("content") or ""


def require_t4s():
    """Reject the wrong accelerator before spending time or disk on the model."""
    try:
        listing = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.STDOUT,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError("Enable two T4 GPUs or use PREPARE_ONLY = True.") from exc
    names = [name.strip() for name in listing.splitlines() if name.strip()]
    if len(names) != 2 or not all(name.endswith(" T4") for name in names):
        raise RuntimeError(f"Choose the dual T4 accelerator. Found {names}.")
