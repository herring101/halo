"""Collect time-bounded v3 teacher trajectories on Modal."""

import argparse
import gzip
import json
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import modal
from serving import BASE_MODEL, BASE_REVISION, GPU, VLLM_IMAGE, serve_command, wait_healthy

DATA = Path(__file__).resolve().parents[1] / "data"
sys.path.insert(0, str(DATA))

from selfdistill import MODEL_ALIAS  # noqa: E402
from v3_distill import generate  # noqa: E402

APP_NAME = "halo-ipi-data-v3"
PILOT_TIMEOUT = 420
BATCH_TIMEOUT = 1250
STARTUP_TIMEOUT = 90
CACHE = Path("/cache")
VOLUME_OUTPUT = Path("ipi/data-v3")

app = modal.App(APP_NAME)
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
    .add_local_python_source("serving", "selfdistill", "v3_distill", "v3_state")
)
resources = {
    "image": image,
    "gpu": GPU,
    "cpu": 2,
    "memory": 16384,
    "volumes": {str(CACHE): cache},
    "startup_timeout": STARTUP_TIMEOUT,
    "max_containers": 1,
    "scaledown_window": 2,
    "retries": 0,
}


def validate_run(run_name: str, workers: int, size: int, pilot_run: bool) -> None:
    """Require a Volume path segment, bounded concurrency, and the run's fixture count."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", run_name):
        raise ValueError("Use a run name of at most 64 lowercase letters, digits, and dashes")
    if not 1 <= workers <= 64:
        raise ValueError("Use between 1 and 64 workers")
    if (pilot_run and size not in (40, 80)) or not 1 <= size <= 1200:
        raise ValueError("Supply 40 or 80 fixtures for a pilot or up to 1,200 for a batch")


def _checkpoint(output: Path, results: list[dict]) -> None:
    if results:
        with gzip.open(output / "attempts.jsonl.gz", "at", encoding="utf-8") as stream:
            for result in results:
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
        cache.commit()


def _collect(payload: bytes, run_name: str, workers: int, seconds: int, timeout: int, pilot_run: bool) -> dict:
    started = time.monotonic()
    fixtures = json.loads(gzip.decompress(payload))
    validate_run(run_name, workers, len(fixtures), pilot_run)
    if not 120 <= seconds <= timeout:
        raise ValueError(f"Use a collection budget between 120 and {timeout} seconds")
    output = CACHE / VOLUME_OUTPUT / run_name
    output.mkdir(parents=True, exist_ok=False)
    report = {"gpu": GPU, "image": VLLM_IMAGE, "model": BASE_MODEL, "revision": BASE_REVISION}
    weights = CACHE / "models" / f"{BASE_MODEL.replace('/', '--')}@{BASE_REVISION}"
    results = {}
    generation_started = None
    generation_finished = None
    log_path = output / "vllm.log"
    try:
        if not (weights / "model.safetensors.index.json").is_file() or not any(weights.glob("model*.safetensors")):
            raise RuntimeError("The pinned base weights are missing from halo-ipi-cache")
        with (
            log_path.open("wb") as log,
            subprocess.Popen(
                serve_command(str(weights), MODEL_ALIAS, 0), stdout=log, stderr=subprocess.STDOUT
            ) as server,
        ):
            try:
                wait_healthy(server, deadline_s=min(270, started + seconds - 75 - time.monotonic()))
                generation_started = time.monotonic()
                pending = []
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    calls = {
                        pool.submit(generate, fixture, started + seconds - 60): position
                        for position, fixture in enumerate(fixtures)
                    }
                    for call in as_completed(calls):
                        result = results[calls[call]] = call.result()
                        if result["attempts"]:
                            pending.append(result)
                        if len(pending) >= 32:
                            _checkpoint(output, pending)
                            pending.clear()
                _checkpoint(output, pending)
            finally:
                generation_finished = time.monotonic()
                server.terminate()
                try:
                    server.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
    except (RuntimeError, TimeoutError) as exc:
        report["server_error"] = str(exc)
    finally:
        ordered = [results[position] for position in sorted(results)]
        if generation_started is not None and generation_finished is not None:
            report["startup_seconds"] = round(generation_started - started, 3)
            report["generation_seconds"] = round(generation_finished - generation_started, 3)
        report["container_seconds"] = round(time.monotonic() - started, 3)
        report["scheduled"] = len(fixtures)
        report["attempted"] = sum(bool(result["attempts"]) for result in ordered)
        with gzip.open(output / "raw.json.gz", "wt", encoding="utf-8") as stream:
            json.dump({"results": ordered}, stream, ensure_ascii=False)
        (output / "timing.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        cache.commit()
    return report


@app.function(**resources, timeout=PILOT_TIMEOUT)
def pilot(payload: bytes, run_name: str, workers: int, seconds: int = PILOT_TIMEOUT) -> dict:
    return _collect(payload, run_name, workers, seconds, PILOT_TIMEOUT, True)


@app.function(**resources, timeout=BATCH_TIMEOUT)
def batch(payload: bytes, run_name: str, workers: int, seconds: int = BATCH_TIMEOUT) -> dict:
    return _collect(payload, run_name, workers, seconds, BATCH_TIMEOUT, False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Spawn an already deployed collection function")
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--seconds", type=int)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    cases = json.loads(args.fixtures.read_text(encoding="utf-8"))
    validate_run(args.run_name, args.workers, len(cases), args.pilot)
    timeout = PILOT_TIMEOUT if args.pilot else BATCH_TIMEOUT
    seconds = timeout if args.seconds is None else args.seconds
    if not 120 <= seconds <= timeout:
        parser.error(f"--seconds must be between 120 and {timeout}")
    payload = gzip.compress(json.dumps(cases, ensure_ascii=False).encode())
    function = modal.Function.from_name(APP_NAME, "pilot" if args.pilot else "batch")
    call = function.spawn(payload, args.run_name, args.workers, seconds)
    print(call.object_id, VOLUME_OUTPUT / args.run_name, flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
