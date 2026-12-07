"""Start the pinned Ministral server inside a Modal container."""

import json
import subprocess
import time
import urllib.request

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
GPU = "H100"
BASE_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
BASE_REVISION = "fb3313d27dd71163eb24636a1845883489b542f2"
# The HF config route has no query scaling past this point.
MAX_MODEL_LEN = 16384


def serve_command(weights: str, served_name: str, seed: int) -> list[str]:
    return [
        "vllm", "serve", weights,
        "--served-model-name", served_name,
        "--host", "127.0.0.1", "--port", "8000",
        "--max-model-len", str(MAX_MODEL_LEN),
        "--gpu-memory-utilization", "0.9",
        "--tokenizer-mode", "hf", "--config-format", "hf", "--load-format", "hf",
        "--enable-auto-tool-choice", "--tool-call-parser", "mistral",
        "--enable-prefix-caching",
        "--generation-config", "vllm",
        "--limit-mm-per-prompt", json.dumps({"image": 0}),
        "--seed", str(seed),
    ]  # fmt: skip


def wait_healthy(server: subprocess.Popen, deadline_s: float) -> None:
    start = time.monotonic()
    while time.monotonic() - start < deadline_s:
        if server.poll() is not None:
            raise RuntimeError(f"vllm serve exited with {server.returncode} before it was healthy")
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5) as response:
                if response.status == 200:
                    return
        except OSError:
            pass
        time.sleep(5)
    raise TimeoutError(f"vllm serve not healthy after {deadline_s:.0f}s")
