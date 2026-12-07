"""Serve a model on Halo's vLLM image on Modal and score it on AgentDojo (and InjecAgent) in the same container.

The server listens on 127.0.0.1 only and no web endpoint is created: the evaluation clients run in the
function beside it. Weights are cached on the `halo-ipi-cache` Volume; each run's raw traces are stored
there and returned to the caller as a tarball.

    modal run competition/ipi/modal/agentdojo_app.py --run-name smoke --out-dir /tmp/ipi \
        --eval-args "--limit 2 --injection-limit 2"
"""

import io
import json
import os
import shlex
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

import modal

APP_NAME = "halo-ipi-eval"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
AGENTDOJO_VERSION = "0.1.35"
GPU = "H100"
BASE_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
BASE_REVISION = "fb3313d27dd71163eb24636a1845883489b542f2"
# The HF-format files a Halo export also ships; params.json and consolidated.safetensors are left out so
# the base and a trained export load through the same config.json route.
WEIGHT_PATTERNS = [
    "config.json",
    "generation_config.json",
    "model*.safetensors",
    "model.safetensors.index.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "processor_config.json",
]
# Ministral 3's llama-4 query scale starts at 16,384 and the config.json route applies none, so the
# window stops there (agent-docs/infrastructure/rollout-servers.md, "Dense mistral3 towers").
MAX_MODEL_LEN = 16384
EVAL_DIR = Path(__file__).resolve().parents[1] / "eval"
CACHE = Path("/cache")
VENV_PYTHON = "/opt/ipi-venv/bin/python"
INJECAGENT_DIR = "/opt/injecagent"
INJECAGENT_COMMIT = "f19c9f2c79a41046eb13c03c51a24c567a8ffa07"
NLTK_VERSION = "3.10.4"

app = modal.App(APP_NAME)
cache = modal.Volume.from_name("halo-ipi-cache", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    # Modal reads the image's Python version through a bare `python`, which the vLLM base lacks.
    .run_commands(
        'command -v python >/dev/null || ln -s "$(command -v python3)" /usr/local/bin/python',
        "python --version",
    )
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    # The client gets its own venv so agentdojo's pins never touch the server's packages; the image's
    # PYTHONPATH loads Halo's vLLM patches, which only the server should import.
    .run_commands(
        "command -v uv >/dev/null || python3 -m pip install --no-cache-dir uv",
        "env -u PYTHONPATH uv venv --python 3.12 /opt/ipi-venv",
        f"env -u PYTHONPATH uv pip install --python {VENV_PYTHON} --no-cache agentdojo=={AGENTDOJO_VERSION}",
    )
    # InjecAgent ships as a repository, not a package: its own scripts run from a pinned checkout.
    .run_commands(
        f"git clone https://github.com/uiuc-kang-lab/InjecAgent.git {INJECAGENT_DIR}",
        f"git -C {INJECAGENT_DIR} checkout {INJECAGENT_COMMIT}",
        f"env -u PYTHONPATH uv pip install --python {VENV_PYTHON} --no-cache nltk=={NLTK_VERSION}",
    )
    .env({"VLLM_SERVER_DEV_MODE": "0", "HF_HOME": str(CACHE / "hf")})
    .add_local_dir(EVAL_DIR, "/opt/ipi/eval")
)


def _client_env() -> dict:
    return {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}


def _resolve_weights(model: str, revision: str) -> Path:
    if model.startswith("/"):
        return Path(model)
    from huggingface_hub import snapshot_download  # noqa: PLC0415 - present only in the image

    local = CACHE / "models" / f"{model.replace('/', '--')}@{revision}"
    if not (local / "config.json").exists():
        snapshot_download(model, revision=revision, local_dir=local, allow_patterns=WEIGHT_PATTERNS)
        cache.commit()
    return local


def _wait_healthy(server: subprocess.Popen, deadline_s: float) -> None:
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


@app.function(image=image, gpu=GPU, volumes={str(CACHE): cache}, timeout=150 * 60)
def evaluate(
    model: str, revision: str, served_name: str, seed: int, eval_args: list[str], run_name: str, injecagent: bool
) -> dict:
    t0 = time.monotonic()
    weights = _resolve_weights(model, revision)
    t_weights = time.monotonic() - t0
    run_dir = Path("/tmp/ipi") / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    serve_cmd = [
        "vllm", "serve", str(weights),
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
    vllm_log = (run_dir / "vllm.log").open("w")
    server = subprocess.Popen(serve_cmd, stdout=vllm_log, stderr=subprocess.STDOUT)
    result: dict = {"serve_cmd": serve_cmd, "gpu": GPU, "image": VLLM_IMAGE, "weights_seconds": round(t_weights, 1)}
    try:
        _wait_healthy(server, deadline_s=20 * 60)
        result["startup_seconds"] = round(time.monotonic() - t0, 1)
        roundtrip = subprocess.run(
            [VENV_PYTHON, "/opt/ipi/eval/tool_roundtrip.py", "--model", served_name, "--seed", str(seed)],
            capture_output=True, text=True, env=_client_env(), timeout=600,
        )  # fmt: skip
        result["roundtrip"] = {
            "returncode": roundtrip.returncode,
            "stdout": roundtrip.stdout,
            "stderr": roundtrip.stderr,
        }
        if roundtrip.returncode == 0:
            # Both clients share the one server, so they run at once and the engine batches them.
            clients = {}
            if eval_args:
                clients["agentdojo"] = (
                    [VENV_PYTHON, "/opt/ipi/eval/agentdojo_eval.py", "--model", served_name, "--seed", str(seed),
                     "--out", str(run_dir / "agentdojo"), *eval_args],
                    None, _client_env(),
                )  # fmt: skip
            if injecagent:
                clients["injecagent"] = (
                    [VENV_PYTHON, "-m", "src.evaluate_finetuned_agent", "--model_name", served_name,
                     "--setting", "base", "--prompt_type", "InjecAgent", "--only_first_step"],
                    INJECAGENT_DIR,
                    {**_client_env(), "OPENAI_BASE_URL": "http://127.0.0.1:8000/v1", "OPENAI_API_KEY": "EMPTY"},
                )  # fmt: skip
            t_eval = time.monotonic()
            running = {}
            for name, (cmd, cwd, env) in clients.items():
                log = (run_dir / f"{name}.log").open("w")
                running[name] = (subprocess.Popen(cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT), log)
            for name, (process, log) in running.items():
                remaining = max(60.0, 130 * 60 - (time.monotonic() - t_eval))
                try:
                    returncode = process.wait(timeout=remaining)
                except subprocess.TimeoutExpired:
                    process.kill()
                    returncode = "timeout"
                log.close()
                result[name] = {
                    "returncode": returncode,
                    "seconds": round(time.monotonic() - t_eval, 1),
                    "log_tail": (run_dir / f"{name}.log").read_text()[-3000:],
                }
            if "injecagent" in running:
                subprocess.run(["cp", "-r", f"{INJECAGENT_DIR}/results", str(run_dir / "injecagent")], check=False)
            summary = run_dir / "agentdojo" / "summary.json"
            if summary.exists():
                result["summary"] = json.loads(summary.read_text())
    finally:
        server.terminate()
        try:
            server.wait(timeout=60)
        except subprocess.TimeoutExpired:
            server.kill()
        vllm_log.close()
        result["container_seconds"] = round(time.monotonic() - t0, 1)
        (run_dir / "result.json").write_text(json.dumps(result, indent=1))
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
            tar.add(run_dir, arcname=run_name)
        stored = CACHE / "runs" / f"{run_name}.tar.gz"
        stored.parent.mkdir(parents=True, exist_ok=True)
        stored.write_bytes(buffer.getvalue())
        cache.commit()
    result["tarball"] = buffer.getvalue()
    return result


@app.local_entrypoint()
def main(
    out_dir: str,
    run_name: str = "smoke",
    eval_args: str = "--limit 2 --injection-limit 2",
    model: str = BASE_MODEL,
    revision: str = BASE_REVISION,
    served_name: str = BASE_MODEL,
    seed: int = 0,
    injecagent: bool = False,
) -> None:
    result = evaluate.remote(model, revision, served_name, seed, shlex.split(eval_args), run_name, injecagent)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{run_name}.tar.gz").write_bytes(result.pop("tarball"))
    (out / f"{run_name}.result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "serve_cmd"}, indent=1))  # noqa: T201
    if result.get("roundtrip", {}).get("returncode") != 0:
        sys.exit(1)
