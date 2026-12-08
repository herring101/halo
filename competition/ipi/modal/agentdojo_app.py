"""Serve a model on Halo's vLLM image on Modal and score it on AgentDojo (and InjecAgent) in the same container.

The function runs `eval/run_eval.py`, the entry point a GPU node without Modal uses, on the image's own
vLLM: the server listens on 127.0.0.1 only and no web endpoint is created. Weights are cached on the
`halo-ipi-cache` Volume; each run's raw traces are stored there and returned to the caller as a tarball.

    modal run competition/ipi/modal/agentdojo_app.py --run-name smoke --out-dir /tmp/ipi \
        --eval-args "--limit 2 --injection-limit 2"
"""

import io
import json
import shlex
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import modal
from serving import BASE_MODEL, BASE_REVISION, GPU, VLLM_IMAGE

EVAL_DIR = Path(__file__).resolve().parents[1] / "eval"
sys.path.insert(0, str(EVAL_DIR))

from run_eval import AGENTDOJO_VERSION, INJECAGENT_COMMIT, INJECAGENT_REPO, NLTK_VERSION, WEIGHT_PATTERNS  # noqa: E402

APP_NAME = "halo-ipi-eval"
CACHE = Path("/cache")
VENV_PYTHON = "/opt/ipi-venv/bin/python"
INJECAGENT_DIR = "/opt/injecagent"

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
        f"git clone {INJECAGENT_REPO} {INJECAGENT_DIR}",
        f"git -C {INJECAGENT_DIR} checkout {INJECAGENT_COMMIT}",
        f"env -u PYTHONPATH uv pip install --python {VENV_PYTHON} --no-cache nltk=={NLTK_VERSION}",
    )
    .env({"VLLM_SERVER_DEV_MODE": "0", "HF_HOME": str(CACHE / "hf")})
    .add_local_dir(EVAL_DIR, "/opt/ipi/eval")
    .add_local_python_source("serving", "run_eval")
)


def _resolve_weights(model: str, revision: str) -> Path:
    if model.startswith("/"):
        return Path(model)
    from huggingface_hub import snapshot_download  # noqa: PLC0415 - present only in the image

    local = CACHE / "models" / f"{model.replace('/', '--')}@{revision}"
    if not (local / "config.json").exists():
        snapshot_download(model, revision=revision, local_dir=local, allow_patterns=WEIGHT_PATTERNS)
        cache.commit()
    return local


@app.function(image=image, gpu=GPU, volumes={str(CACHE): cache}, timeout=150 * 60)
def evaluate(
    model: str, revision: str, served_name: str, seed: int, eval_args: list[str], run_name: str, injecagent: bool
) -> dict:
    t0 = time.monotonic()
    weights = _resolve_weights(model, revision)
    t_weights = time.monotonic() - t0
    run_dir = Path("/tmp/ipi") / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    # The same entry point a GPU node without Modal runs, here on the image's own vLLM and prebuilt clients.
    cmd = [
        "python3", "/opt/ipi/eval/run_eval.py", "--server", "local", "--model", model, "--revision", revision,
        "--weights-dir", str(weights), "--served-name", served_name, "--seed", str(seed), "--out", str(run_dir),
        "--work-dir", "/tmp/ipi-work", "--client-python", VENV_PYTHON, "--injecagent-dir", INJECAGENT_DIR,
        f"--agentdojo-args={shlex.join(eval_args)}",
        *([] if eval_args else ["--no-agentdojo"]), *([] if injecagent else ["--no-injecagent"]),
    ]  # fmt: skip
    result: dict = {"gpu": GPU, "image": VLLM_IMAGE, "weights_seconds": round(t_weights, 1), "cmd": cmd}
    try:
        with (run_dir / "run_eval.log").open("w") as log:
            result["returncode"] = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
        seed_result = run_dir / f"seed{seed}" / "eval.json"
        if seed_result.exists():
            per_seed = json.loads(seed_result.read_text())
            result["serve_cmd"] = per_seed["server"]["command"]
            result["startup_seconds"] = per_seed["server"].get("startup_seconds")
            for key in ("roundtrip", "agentdojo", "injecagent", "headline"):
                if key in per_seed:
                    result[key] = per_seed[key]
            result["summary"] = (per_seed.get("agentdojo") or {}).get("summary")
        result["log_tail"] = (run_dir / "run_eval.log").read_text()[-3000:]
    finally:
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
    if result.get("returncode") != 0:
        sys.exit(1)
