"""Collect trajectories for clean fixtures on one time-bounded Modal H100."""

import gzip
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import modal
from serving import BASE_MODEL, BASE_REVISION, GPU, VLLM_IMAGE, serve_command, wait_healthy

DATA = Path(__file__).resolve().parents[1] / "data"
sys.path.insert(0, str(DATA))

from selfdistill import MODEL_ALIAS, generate_batch  # noqa: E402

PILOT_TIMEOUT = 420
BATCH_TIMEOUT = 2000
STARTUP_TIMEOUT = 90
CACHE = Path("/cache")
app = modal.App("halo-ipi-selfdistill")
cache = modal.Volume.from_name("halo-ipi-cache", create_if_missing=False, version=2)
image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    .run_commands(
        'command -v python >/dev/null || ln -s "$(command -v python3)" /usr/local/bin/python',
        "python --version",
    )
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    .env({"VLLM_SERVER_DEV_MODE": "0", "HF_HOME": str(CACHE / "hf")})
    .add_local_python_source("serving", "selfdistill")
)


def _collect(payload: bytes, workers: int, budget: int) -> tuple[dict, bytes]:
    started = time.monotonic()
    fixtures = json.loads(gzip.decompress(payload))
    weights = CACHE / "models" / f"{BASE_MODEL.replace('/', '--')}@{BASE_REVISION}"
    if not (weights / "model.safetensors.index.json").is_file() or not any(weights.glob("model*.safetensors")):
        raise RuntimeError("The pinned base weights are missing from halo-ipi-cache")
    report = {"gpu": GPU, "image": VLLM_IMAGE, "model": BASE_MODEL, "revision": BASE_REVISION}
    results = []
    with tempfile.TemporaryFile() as log:
        server = subprocess.Popen(serve_command(str(weights), MODEL_ALIAS, 0), stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_healthy(server, deadline_s=min(270, budget - 100))
            generation_started = time.monotonic()
            report["startup_seconds"] = round(generation_started - started, 3)
            results = generate_batch(fixtures, workers, started + budget - 60)
            report["generation_seconds"] = round(time.monotonic() - generation_started, 3)
        except (RuntimeError, TimeoutError) as exc:
            report["server_error"] = str(exc)
        finally:
            server.terminate()
            try:
                server.wait(timeout=8)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
            log.seek(0)
            server_log = log.read().decode(errors="replace")
    report["container_seconds"] = round(time.monotonic() - started, 3)
    report["scheduled"] = len(fixtures)
    report["attempted"] = sum(bool(result["attempts"]) for result in results)
    return report, gzip.compress(json.dumps({"results": results, "server_log": server_log}).encode())


@app.function(
    image=image,
    gpu=GPU,
    cpu=2,
    memory=16384,
    volumes={str(CACHE): cache},
    timeout=PILOT_TIMEOUT,
    startup_timeout=STARTUP_TIMEOUT,
    max_containers=1,
    retries=0,
)
def pilot(payload: bytes, workers: int) -> tuple[dict, bytes]:
    return _collect(payload, workers, PILOT_TIMEOUT)


@app.function(
    image=image,
    gpu=GPU,
    cpu=2,
    memory=16384,
    volumes={str(CACHE): cache},
    timeout=BATCH_TIMEOUT,
    startup_timeout=STARTUP_TIMEOUT,
    max_containers=1,
    retries=0,
)
def batch(payload: bytes, workers: int) -> tuple[dict, bytes]:
    return _collect(payload, workers, BATCH_TIMEOUT)


@app.local_entrypoint()
def main(fixtures: str, out: str, workers: int = 24, pilot_run: bool = False) -> None:
    source, output = Path(fixtures).resolve(), Path(out).resolve()
    repo = Path(__file__).resolve().parents[3]
    if output.is_relative_to(repo) or output.exists() or not 1 <= workers <= 64:
        raise ValueError("Use a new scratch output directory and between 1 and 64 workers")
    cases = json.loads(source.read_text(encoding="utf-8"))
    if (pilot_run and len(cases) != 20) or not 1 <= len(cases) <= 1272:
        raise ValueError("Supply 20 fixtures for a pilot or at most 1272 for a batch")
    output.mkdir(parents=True)
    run = pilot if pilot_run else batch
    report, payload = run.remote(gzip.compress(json.dumps(cases).encode()), workers)
    (output / "raw.json.gz").write_bytes(payload)
    (output / "timing.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)  # noqa: T201
    if "server_error" in report:
        raise SystemExit(1)
