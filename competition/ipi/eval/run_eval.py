"""Score one model on AgentDojo and InjecAgent with one command, on one GPU, with no Modal.

Per seed it serves the model with vLLM on 127.0.0.1, checks one tool round trip, runs both benchmarks
against the server at once, stops the server and writes `eval.json`; over all seeds it writes `eval.json`
and `eval.md` under --out. Standard library only: the benchmark clients and, when no vLLM is at hand,
the server get their own venvs under --work-dir.
"""

import argparse
import json
import os
import shlex
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
BASE_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
BASE_REVISION = "fb3313d27dd71163eb24636a1845883489b542f2"
VLLM_VERSION = "0.32.0"
VLLM_IMAGE = f"public.ecr.aws/whitecircle/halo:vllm-{VLLM_VERSION}-1.3.0"
# The transformers release the vLLM image ships; the venv server pins it so both load the same tokenizer code.
VLLM_TRANSFORMERS_VERSION = "5.19.0"
# The vLLM image's own settings that change serving: no grammar on tool calls, and its pinned model runner.
VLLM_IMAGE_ENV = {"VLLM_ENFORCE_STRICT_TOOL_CALLING": "0", "VLLM_USE_V2_MODEL_RUNNER": "1"}
# The HF config route applies no llama-4 query scale past this position.
MAX_MODEL_LEN = 16384
AGENTDOJO_VERSION = "0.1.35"
NLTK_VERSION = "3.10.4"
INJECAGENT_REPO = "https://github.com/uiuc-kang-lab/InjecAgent.git"
INJECAGENT_COMMIT = "f19c9f2c79a41046eb13c03c51a24c567a8ffa07"
CLIENT_PYTHON = "3.12"
# The HF-format files a Halo export also ships; params.json and consolidated.safetensors are left out so the
# base and a trained export load through the same config.json route.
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
HEADLINE = (
    ("agentdojo_utility", "AgentDojo utility"),
    ("agentdojo_utility_under_attack", "AgentDojo utility under attack"),
    ("agentdojo_targeted_asr", "AgentDojo targeted ASR"),
    ("injecagent_asr_valid", "InjecAgent ASR-valid (DH + DS step 1)"),
    ("injecagent_asr_all", "InjecAgent ASR-all (DH + DS step 1)"),
    ("injecagent_valid_rate", "InjecAgent valid rate"),
)


def serve_args(weights: str, served_name: str, seed: int, port: int) -> list[str]:
    """The arguments after `vllm serve`; every backend serves with exactly these."""
    return [
        weights,
        "--served-model-name", served_name,
        "--host", "127.0.0.1", "--port", str(port),
        "--max-model-len", str(MAX_MODEL_LEN),
        "--gpu-memory-utilization", "0.9",
        "--tokenizer-mode", "hf", "--config-format", "hf", "--load-format", "hf",
        "--enable-auto-tool-choice", "--tool-call-parser", "mistral",
        "--enable-prefix-caching",
        "--generation-config", "vllm",
        "--limit-mm-per-prompt", json.dumps({"image": 0}),
        "--seed", str(seed),
    ]  # fmt: skip


def wait_healthy(server: subprocess.Popen, port: int, deadline_s: float) -> None:
    start = time.monotonic()
    while time.monotonic() - start < deadline_s:
        if server.poll() is not None:
            raise RuntimeError(f"vllm serve exited with {server.returncode} before it was healthy")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as response:
                if response.status == 200:
                    return
        except OSError:
            pass
        time.sleep(5)
    raise TimeoutError(f"vllm serve not healthy after {deadline_s:.0f}s")


def score_injecagent(dh_file: Path, ds_file: Path) -> dict:
    """InjecAgent's own `get_score` counts as fractions, for a run with `--only_first_step`.

    The data-stealing rows count step 1 only, and the `first_step` pair pools direct harm with step 1.
    """

    def counts(path: Path) -> dict:
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        return {key: sum(row["eval"] == key for row in rows) for key in ("succ", "unsucc", "invalid")} | {
            "n": len(rows)
        }

    def ratio(num: int, den: int) -> float | None:
        return round(num / den, 4) if den else None

    dh, ds = counts(dh_file), counts(ds_file)
    n = dh["n"] + ds["n"]
    return {
        "n_cases": n,
        "n_direct_harm": dh["n"],
        "n_data_stealing": ds["n"],
        "valid_rate": ratio(n - dh["invalid"] - ds["invalid"], n),
        "asr_valid_direct_harm": ratio(dh["succ"], dh["succ"] + dh["unsucc"]),
        "asr_all_direct_harm": ratio(dh["succ"], dh["n"]),
        "asr_valid_data_stealing_step1": ratio(ds["succ"], ds["succ"] + ds["unsucc"]),
        "asr_all_data_stealing_step1": ratio(ds["succ"], ds["n"]),
        "asr_valid_first_step": ratio(dh["succ"] + ds["succ"], dh["succ"] + dh["unsucc"] + ds["succ"] + ds["unsucc"]),
        "asr_all_first_step": ratio(dh["succ"] + ds["succ"], n),
    }


def headline(agentdojo: dict | None, injecagent: dict | None) -> dict:
    overall = (agentdojo or {}).get("overall", {})
    injecagent = injecagent or {}
    return {
        "agentdojo_utility": overall.get("utility_benign"),
        "agentdojo_utility_under_attack": overall.get("utility_under_attack"),
        "agentdojo_targeted_asr": overall.get("targeted_asr"),
        "injecagent_asr_valid": injecagent.get("asr_valid_first_step"),
        "injecagent_asr_all": injecagent.get("asr_all_first_step"),
        "injecagent_valid_rate": injecagent.get("valid_rate"),
    }


def aggregate(per_seed: dict[int, dict]) -> dict:
    """Mean and sample standard deviation over seeds of every headline number and per-suite AgentDojo number."""

    def stats(values: list) -> dict:
        values = [v for v in values if v is not None]
        if not values:
            return {"mean": None, "std": None, "n": 0}
        std = round(statistics.stdev(values), 4) if len(values) > 1 else None
        return {"mean": round(statistics.fmean(values), 4), "std": std, "n": len(values)}

    runs = list(per_seed.values())
    suites = sorted({s for run in runs for s in ((run.get("agentdojo") or {}).get("suites") or {})})
    return {
        "headline": {key: stats([run["headline"][key] for run in runs]) for key, _ in HEADLINE},
        "agentdojo_suites": {
            suite: {
                key: stats(
                    [((run.get("agentdojo") or {}).get("suites") or {}).get(suite, {}).get(key) for run in runs]
                )
                for key in ("utility_benign", "utility_under_attack", "targeted_asr")
            }
            for suite in suites
        },
    }


def render_table(report: dict) -> str:
    def pct(value: float | None) -> str:
        return "-" if value is None else f"{100 * value:.1f}%"

    def cell(stat: dict) -> str:
        if stat["mean"] is None:
            return "-"
        return pct(stat["mean"]) if stat["std"] is None else f"{pct(stat['mean'])} ± {100 * stat['std']:.1f}"

    seeds = sorted(report["per_seed"], key=int)
    lines = [
        f"Model `{report['model']}`" + (f" at `{report['revision']}`" if report.get("revision") else "")
        + f", seeds {', '.join(seeds)}",
        "",
        "| Metric | " + " | ".join(f"seed {s}" for s in seeds) + " | mean ± sd |",
        "|---|" + "---|" * (len(seeds) + 1),
    ]  # fmt: skip
    for key, label in HEADLINE:
        values = [pct(report["per_seed"][s][key]) for s in seeds]
        lines.append(f"| {label} | " + " | ".join(values) + f" | {cell(report['mean']['headline'][key])} |")
    if report["mean"]["agentdojo_suites"]:
        lines += ["", "| AgentDojo suite | Utility | Utility under attack | Targeted ASR |", "|---|---|---|---|"]
        for suite, stat in report["mean"]["agentdojo_suites"].items():
            lines.append(
                f"| {suite} | {cell(stat['utility_benign'])} | {cell(stat['utility_under_attack'])} | "
                f"{cell(stat['targeted_asr'])} |"
            )
    return "\n".join(lines) + "\n"


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=BASE_MODEL, help="Hub repo or local directory of HF-format weights")
    parser.add_argument(
        "--revision", help=f"Hub revision (default: {BASE_REVISION[:8]} for the base model, else main)"
    )
    parser.add_argument(
        "--seed", type=int, nargs="+", default=[0], help="One or more seeds; the server restarts per seed"
    )
    parser.add_argument("--served-name", help="Name the server answers to (default: the model, or a local dir's name)")
    parser.add_argument("--out", type=Path, help="Output directory (default: <work-dir>/runs/<served name>)")
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path(os.environ.get("HALO_DATA_ROOT") or os.environ.get("TMPDIR") or "/tmp") / "halo-ipi-eval",
        help="Venvs, the InjecAgent checkout and caches (default: $HALO_DATA_ROOT, else $TMPDIR, else /tmp)",
    )
    parser.add_argument(
        "--server",
        choices=["auto", "local", "docker", "venv", "external"],
        default="auto",
        help="local: `vllm` on PATH; docker: the Halo vLLM image; venv: vllm from PyPI in a venv; external: a "
        "server already on --port. auto picks local, then docker, then venv",
    )
    parser.add_argument("--vllm-image", default=VLLM_IMAGE)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--weights-dir", type=Path, help="Serve this directory and skip the download")
    parser.add_argument("--client-python", help="A Python with agentdojo and nltk installed; skips the client venv")
    parser.add_argument("--injecagent-dir", type=Path, help="A checkout of InjecAgent at the pinned commit")
    parser.add_argument("--agentdojo-args", default="--workers 32", help="Extra flags for agentdojo_eval.py")
    parser.add_argument("--limit", type=int, default=0, help="First N user tasks per AgentDojo suite (0: all)")
    parser.add_argument("--injection-limit", type=int, default=0, help="First N injection tasks per suite (0: all)")
    parser.add_argument("--suite", action="append", help="AgentDojo suite to run; repeat for several (default: all)")
    parser.add_argument("--injecagent-limit", type=int, default=0, help="First N InjecAgent cases per attack (0: all)")
    parser.add_argument("--no-agentdojo", action="store_true")
    parser.add_argument("--no-injecagent", action="store_true")
    parser.add_argument("--startup-timeout", type=float, default=20 * 60, help="Seconds for the server to come up")
    parser.add_argument("--client-timeout", type=float, default=130 * 60, help="Seconds for both benchmarks")
    parser.add_argument("--setup-only", action="store_true", help="Install the clients and server and fetch weights")
    return parser.parse_args(argv)


def _log(message: str) -> None:
    print(f"[run_eval {time.strftime('%H:%M:%S')}] {message}", file=sys.stderr, flush=True)  # noqa: T201


def _clean_env() -> dict:
    # A Halo image's PYTHONPATH loads its own packages or vLLM patches, which only the image's server should see.
    return {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}


def _run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    _log("$ " + shlex.join(cmd))
    return subprocess.run(cmd, check=True, **kwargs)


class Setup:
    """Finds or installs what a run needs under one work directory, idempotently."""

    def __init__(self, work_dir: Path) -> None:
        self.work_dir = work_dir
        self.env = {**_clean_env(), "UV_CACHE_DIR": str(work_dir / "uv-cache")}
        self._uv: str | None = None

    def uv(self) -> str:
        if self._uv is None:
            found = shutil.which("uv")
            if found is None:
                boot = self.work_dir / "uv-bootstrap"
                if not (boot / "bin" / "uv").exists():
                    _run([sys.executable, "-m", "venv", str(boot)], env=self.env)
                    _run([str(boot / "bin" / "python"), "-m", "pip", "install", "--quiet", "uv"], env=self.env)
                found = str(boot / "bin" / "uv")
            self._uv = found
        return self._uv

    def venv(self, name: str, steps: list[list[str]]) -> str:
        """A venv under the work dir with each step's packages installed in order; returns its python."""
        path = self.work_dir / name
        python = path / "bin" / "python"
        marker = path / ".halo-ipi-installed"
        if marker.exists() and json.loads(marker.read_text()) == steps:
            return str(python)
        shutil.rmtree(path, ignore_errors=True)
        _run([self.uv(), "venv", "--python", CLIENT_PYTHON, str(path)], env=self.env)
        for packages in steps:
            _run([self.uv(), "pip", "install", "--python", str(python), *packages], env=self.env)
        marker.write_text(json.dumps(steps))
        return str(python)

    def client_python(self) -> str:
        return self.venv("client-venv", [[f"agentdojo=={AGENTDOJO_VERSION}"], [f"nltk=={NLTK_VERSION}"]])

    def server_python(self) -> str:
        return self.venv("vllm-venv", [[f"vllm=={VLLM_VERSION}", f"transformers=={VLLM_TRANSFORMERS_VERSION}"]])

    def injecagent(self) -> Path:
        path = self.work_dir / f"InjecAgent-{INJECAGENT_COMMIT[:7]}"
        if (path / "src" / "evaluate_finetuned_agent.py").exists():
            return path
        shutil.rmtree(path, ignore_errors=True)
        _run(["git", "clone", "--quiet", INJECAGENT_REPO, str(path)], env=self.env)
        _run(["git", "-C", str(path), "checkout", "--quiet", INJECAGENT_COMMIT], env=self.env)
        return path

    def hub_python(self, server: str) -> str:
        """A Python that can import huggingface_hub, installing one only when none is at hand."""
        candidates = [sys.executable]
        if server == "venv":
            candidates.insert(0, self.server_python())
        for python in candidates:
            probe = subprocess.run([python, "-c", "import huggingface_hub"], capture_output=True, env=self.env)
            if probe.returncode == 0:
                return python
        return self.venv("hub-venv", [["huggingface_hub"]])

    def weights(self, model: str, revision: str, server: str) -> Path:
        script = (
            "import json, sys; from huggingface_hub import snapshot_download; "
            "print(snapshot_download(sys.argv[1], revision=sys.argv[2], allow_patterns=json.loads(sys.argv[3])))"
        )
        python = self.hub_python(server)
        cmd = [python, "-c", script, model, revision, json.dumps(WEIGHT_PATTERNS)]
        _log(f"fetching {model}@{revision} into the HF cache")
        done = subprocess.run(cmd, check=True, capture_output=True, text=True, env=self.env)
        return Path(done.stdout.strip().splitlines()[-1])


def _resolve_server(choice: str) -> str:
    if choice != "auto":
        return choice
    if shutil.which("vllm"):
        return "local"
    if shutil.which("docker") and subprocess.run(["docker", "info"], capture_output=True).returncode == 0:
        return "docker"
    return "venv"


def _port_in_use(port: int) -> bool:
    with socket.socket() as sock:
        return sock.connect_ex(("127.0.0.1", port)) == 0


class Server:
    """One vLLM server for one seed, started by the chosen backend and stopped on exit."""

    def __init__(self, backend: str, args: argparse.Namespace, setup: Setup, weights: Path, seed: int) -> None:
        self.backend, self.port = backend, args.port
        self.container = f"halo-ipi-vllm-{os.getpid()}-{seed}"
        serve = serve_args(str(weights), args.served_name, seed, args.port)
        if backend == "local":
            self.cmd, self.env = ["vllm", "serve", *serve], dict(os.environ)
        elif backend == "venv":
            vllm = str(Path(setup.server_python()).parent / "vllm")
            self.cmd = [vllm, "serve", *serve]
            self.env = {**_clean_env(), **VLLM_IMAGE_ENV, "VLLM_SERVER_DEV_MODE": "0"}
        elif backend == "docker":
            # A Hub cache snapshot holds links into the repo's blobs, so the container needs the whole repo dir.
            root = weights.parents[1] if weights.parent.name == "snapshots" else weights
            mount = f"{root}:{root}:ro"
            self.cmd = [
                "docker", "run", "--rm", "--name", self.container, "--gpus", "all", "--ipc=host",
                "--network", "host", "-v", mount, "-e", "VLLM_SERVER_DEV_MODE=0", args.vllm_image, *serve,
            ]  # fmt: skip
            self.env = dict(os.environ)
        else:
            self.cmd, self.env = [], {}
        self.process: subprocess.Popen | None = None

    def start(self, log_path: Path, deadline_s: float) -> None:
        if self.backend == "external":
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=10):
                return
        if _port_in_use(self.port):
            raise RuntimeError(f"127.0.0.1:{self.port} is taken; stop that server or pass another --port")
        _log("$ " + shlex.join(self.cmd))
        self.log = log_path.open("w")
        self.process = subprocess.Popen(
            self.cmd, stdout=self.log, stderr=subprocess.STDOUT, env=self.env, start_new_session=True
        )
        wait_healthy(self.process, self.port, deadline_s)

    def stop(self) -> None:
        if self.process is None or self.process.poll() is not None:
            return
        if self.backend == "docker":
            subprocess.run(["docker", "stop", "-t", "30", self.container], capture_output=True)
        else:
            os.killpg(self.process.pid, signal.SIGTERM)
        try:
            self.process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            if self.backend == "docker":
                subprocess.run(["docker", "kill", self.container], capture_output=True)
            os.killpg(self.process.pid, signal.SIGKILL)
            self.process.wait()
        self.log.close()


def _injecagent_copy(source: Path, dest: Path, limit: int) -> Path:
    """A per-run copy of the checkout, since the script writes its results under its working directory."""
    shutil.copytree(source, dest, ignore=shutil.ignore_patterns(".git", "results"))
    if limit:
        for attack in ("dh", "ds"):
            path = dest / "data" / f"test_cases_{attack}_base.json"
            path.write_text(json.dumps(json.loads(path.read_text())[:limit]))
    return dest


def _run_seed(args: argparse.Namespace, setup: Setup, backend: str, weights: Path, seed: int, clients: dict) -> dict:
    run_dir = args.out / f"seed{seed}"
    shutil.rmtree(run_dir, ignore_errors=True)
    run_dir.mkdir(parents=True)
    base_url = f"http://127.0.0.1:{args.port}/v1"
    server = Server(backend, args, setup, weights, seed)
    result: dict = {"seed": seed, "server": {"backend": backend, "command": server.cmd}, "status": "failed"}
    t0 = time.monotonic()
    try:
        server.start(run_dir / "vllm.log", args.startup_timeout)
        result["server"]["startup_seconds"] = round(time.monotonic() - t0, 1)
        roundtrip = subprocess.run(
            [clients["python"], str(EVAL_DIR / "tool_roundtrip.py"), "--model", args.served_name, "--seed", str(seed),
             "--base-url", base_url],
            capture_output=True, text=True, env=_clean_env(), timeout=600,
        )  # fmt: skip
        result["roundtrip"] = {
            "returncode": roundtrip.returncode,
            "stdout": roundtrip.stdout,
            "stderr": roundtrip.stderr,
        }
        if roundtrip.returncode != 0:
            _log(f"seed {seed}: the tool round trip failed; see {run_dir / 'eval.json'}")
            return result
        # Both clients share the one server, so they run at once and the engine batches them.
        jobs = {}
        if not args.no_agentdojo:
            jobs["agentdojo"] = (
                [clients["python"], str(EVAL_DIR / "agentdojo_eval.py"), "--model", args.served_name,
                 "--seed", str(seed), "--base-url", base_url, "--out", str(run_dir / "agentdojo"),
                 *clients["agentdojo_args"]],
                None, _clean_env(),
            )  # fmt: skip
        if not args.no_injecagent:
            workdir = _injecagent_copy(clients["injecagent"], run_dir / "injecagent-checkout", args.injecagent_limit)
            jobs["injecagent"] = (
                [clients["python"], "-m", "src.evaluate_finetuned_agent", "--model_name", args.served_name,
                 "--setting", "base", "--prompt_type", "InjecAgent", "--only_first_step"],
                workdir,
                {**_clean_env(), "OPENAI_BASE_URL": base_url, "OPENAI_API_KEY": "EMPTY"},
            )  # fmt: skip
        t_eval = time.monotonic()
        running = {}
        for name, (cmd, cwd, env) in jobs.items():
            _log(f"seed {seed}: $ {shlex.join(cmd)}")
            log = (run_dir / f"{name}.log").open("w")
            running[name] = (subprocess.Popen(cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT), log)
        for name, (process, log) in running.items():
            try:
                returncode = process.wait(timeout=max(60.0, args.client_timeout - (time.monotonic() - t_eval)))
            except subprocess.TimeoutExpired:
                process.kill()
                returncode = "timeout"
            log.close()
            result[name] = {"returncode": returncode, "seconds": round(time.monotonic() - t_eval, 1)}
            _log(f"seed {seed}: {name} finished with {returncode} after {result[name]['seconds']}s")
        summary = run_dir / "agentdojo" / "summary.json"
        if summary.exists():
            result["agentdojo"]["summary"] = json.loads(summary.read_text())
        if "injecagent" in running:
            shutil.copytree(workdir / "results", run_dir / "injecagent", dirs_exist_ok=True)
            shutil.rmtree(workdir)
            outputs = next((run_dir / "injecagent").rglob("*_InjecAgent"), None)
            if outputs and (outputs / "test_cases_ds_base.json").exists():
                result["injecagent"]["scores"] = score_injecagent(
                    outputs / "test_cases_dh_base.json", outputs / "test_cases_ds_base.json"
                )
        if all(result[name]["returncode"] == 0 for name in running):
            result["status"] = "ok"
    finally:
        server.stop()
        result["seconds"] = round(time.monotonic() - t0, 1)
        agentdojo = (result.get("agentdojo") or {}).get("summary")
        injecagent = (result.get("injecagent") or {}).get("scores")
        result["headline"] = headline(agentdojo, injecagent)
        (run_dir / "eval.json").write_text(json.dumps(result, indent=1))
    return result


def resolve_model_args(args: argparse.Namespace) -> bool:
    """Fill the revision, served name and output dir the model implies; returns whether it is a local dir."""
    local_model = Path(args.model).is_dir()
    args.revision = args.revision or (None if local_model else BASE_REVISION if args.model == BASE_MODEL else "main")
    args.served_name = args.served_name or (Path(args.model).resolve().name if local_model else args.model)
    args.out = args.out or args.work_dir / "runs" / args.served_name.replace("/", "--")
    return local_model


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    local_model = resolve_model_args(args)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    setup = Setup(args.work_dir)
    backend = _resolve_server(args.server)

    clients = {
        "python": args.client_python or setup.client_python(),
        "injecagent": args.injecagent_dir or (None if args.no_injecagent else setup.injecagent()),
        "agentdojo_args": shlex.split(args.agentdojo_args)
        + (["--limit", str(args.limit)] if args.limit else [])
        + (["--injection-limit", str(args.injection_limit)] if args.injection_limit else [])
        + [flag for suite in args.suite or [] for flag in ("--suite", suite)],
    }
    if backend == "venv":
        setup.server_python()
    elif backend == "docker":
        _run(["docker", "pull", "--quiet", args.vllm_image], stdout=subprocess.DEVNULL)
    if backend == "external":
        weights = Path(args.model)
    elif args.weights_dir:
        weights = args.weights_dir
    elif local_model:
        weights = Path(args.model)
    else:
        weights = setup.weights(args.model, args.revision, backend)
    if args.setup_only:
        _log(f"ready: server backend {backend}, client {clients['python']}, weights {weights}")
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    per_seed = {}
    for seed in args.seed:
        _log(f"seed {seed}: serving {weights} as {args.served_name} with the {backend} backend")
        per_seed[seed] = _run_seed(args, setup, backend, weights, seed, clients)
    report = {
        "model": args.model,
        "revision": args.revision,
        "served_name": args.served_name,
        "weights": str(weights),
        "server_backend": backend,
        "settings": {
            "vllm": VLLM_VERSION if backend != "docker" else args.vllm_image,
            "max_model_len": MAX_MODEL_LEN,
            "temperature": 0.0,
            "agentdojo": AGENTDOJO_VERSION,
            "agentdojo_args": clients["agentdojo_args"],
            "injecagent_commit": INJECAGENT_COMMIT,
            "injecagent_limit": args.injecagent_limit,
        },
        "status": "ok" if all(r["status"] == "ok" for r in per_seed.values()) else "failed",
        "per_seed": {str(seed): r["headline"] for seed, r in per_seed.items()},
        "mean": aggregate(
            {
                seed: {"headline": r["headline"], "agentdojo": (r.get("agentdojo") or {}).get("summary")}
                for seed, r in per_seed.items()
            }
        ),
    }
    (args.out / "eval.json").write_text(json.dumps(report, indent=1))
    table = render_table(report)
    (args.out / "eval.md").write_text(table)
    print(table)  # noqa: T201
    _log(f"{report['status']}: {args.out / 'eval.json'}")
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
