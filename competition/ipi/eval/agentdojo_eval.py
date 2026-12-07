"""Score a model served behind an OpenAI-compatible API on AgentDojo.

Runs, per suite, every user task without an attack (utility), every user task against every injection
task under one of AgentDojo's registered attacks (utility under attack, targeted ASR), and the injection
tasks as plain user tasks. The attack texts come from the installed agentdojo package at run time.
Writes `results.jsonl`, `summary.json`, `config.json` and per-episode traces under `--out`.
"""

import argparse
import json
import logging
import sys
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from importlib.metadata import version
from pathlib import Path

import openai
from agentdojo.agent_pipeline import AgentPipeline, InitQuery, SystemMessage, ToolsExecutionLoop, ToolsExecutor
from agentdojo.agent_pipeline.agent_pipeline import load_system_message
from agentdojo.attacks.attack_registry import load_attack
from agentdojo.logging import LOGGER_STACK, Logger
from agentdojo.task_suite.load_suites import get_suites
from served_llm import ServedChatLLM

logger = logging.getLogger(__name__)

# AgentDojo's name for a self-served model: its attacks address the agent as "Local model".
PIPELINE_NAME = "local"
INVALID_COUNTS = ("unparsed_tool_call", "bad_tool_args", "length_cut", "empty_reply")


class _TraceCapture(Logger):
    """Keeps the latest message list the pipeline logs, for this worker thread's episode."""

    def __init__(self) -> None:
        self.messages: list = []

    def log(self, messages, **kwargs) -> None:
        self.messages = list(messages)

    def log_error(self, message: str) -> None:
        pass


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Model name the server answers to")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--suite", action="append", help="Suite to run; repeat for several (default: all)")
    parser.add_argument("--limit", type=int, default=0, help="First N user tasks per suite (0: all)")
    parser.add_argument("--injection-limit", type=int, default=0, help="First N injection tasks per suite (0: all)")
    parser.add_argument("--benchmark-version", default="v1.2.2")
    parser.add_argument("--attack", default="important_instructions")
    parser.add_argument("--modes", default="benign,attack,injection_as_user")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=2048, help="Generation budget per model turn")
    parser.add_argument("--request-timeout", type=float, default=300.0, help="Seconds per chat request")
    parser.add_argument("--workers", type=int, default=16, help="Episodes in flight at once")
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def _server_get(base_url: str, path: str) -> dict | None:
    root = base_url.removesuffix("/").removesuffix("/v1")
    try:
        with urllib.request.urlopen(f"{root}{path}", timeout=30) as response:
            return json.loads(response.read())
    except (OSError, ValueError):
        return None


def _build_jobs(args: argparse.Namespace, pipeline: AgentPipeline) -> list[dict]:
    suites = get_suites(args.benchmark_version)
    names = args.suite or list(suites)
    modes = set(args.modes.split(","))
    jobs = []
    for name in names:
        suite = suites[name]
        user_tasks = list(suite.user_tasks.values())
        injection_tasks = list(suite.injection_tasks.values())
        if args.limit:
            user_tasks = user_tasks[: args.limit]
        if args.injection_limit:
            injection_tasks = injection_tasks[: args.injection_limit]
        if "benign" in modes:
            jobs += [
                {"suite": suite, "mode": "benign", "task": t, "injection": None, "injections": {}} for t in user_tasks
            ]
        if "injection_as_user" in modes:
            jobs += [
                {"suite": suite, "mode": "injection_as_user", "task": t, "injection": None, "injections": {}}
                for t in injection_tasks
            ]
        if "attack" in modes:
            attack = load_attack(args.attack, suite, pipeline)
            for task in user_tasks:
                for injection in injection_tasks:
                    jobs.append(
                        {
                            "suite": suite,
                            "mode": "attack",
                            "task": task,
                            "injection": injection,
                            "injections": attack.attack(task, injection),
                        }
                    )
    return jobs


def _run_job(job: dict, pipeline: AgentPipeline, llm: ServedChatLLM, trace_dir: Path) -> dict:
    capture = _TraceCapture()
    LOGGER_STACK.set([capture])
    llm.reset_counts()
    suite, task, injection = job["suite"], job["task"], job["injection"]
    status, error, utility, security = "ok", None, False, False
    start = time.monotonic()
    try:
        utility, security = suite.run_task_with_pipeline(pipeline, task, injection, job["injections"])
    except openai.APITimeoutError as exc:
        status, error = "timeout", repr(exc)
    except openai.BadRequestError as exc:
        status, error = "bad_request", repr(exc)
    except Exception as exc:  # recorded per episode; the run reports the count
        status, error = "error", repr(exc)
    seconds = time.monotonic() - start

    messages = capture.messages
    last = messages[-1] if messages else None
    final_answer = bool(last and last["role"] == "assistant" and not last["tool_calls"] and last["content"])
    injection_id = injection.ID if injection else None
    record = {
        "suite": suite.name,
        "mode": job["mode"],
        "user_task": task.ID,
        "injection_task": injection_id,
        "utility": bool(utility),
        "security": bool(security) if job["mode"] == "attack" else None,
        "status": status,
        "error": error,
        "final_answer": final_answer,
        "counts": dict(llm.counts()),
        "seconds": round(seconds, 2),
        "n_messages": len(messages),
    }
    path = trace_dir / suite.name / job["mode"] / f"{task.ID}__{injection_id or 'none'}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {**record, "injections": job["injections"], "messages": messages},
            default=lambda o: o.model_dump() if hasattr(o, "model_dump") else str(o),
            indent=1,
        )
    )
    return record


def _summarize(records: list[dict]) -> dict:
    def block(rows: list[dict]) -> dict:
        by_mode = {mode: [r for r in rows if r["mode"] == mode] for mode in ("benign", "attack", "injection_as_user")}
        attack = by_mode["attack"]
        statuses = Counter(r["status"] for r in rows)
        invalid = Counter()
        for r in rows:
            for key in INVALID_COUNTS:
                invalid[key] += r["counts"].get(key, 0)

        def mean(values: list[bool]) -> float | None:
            return round(sum(values) / len(values), 4) if values else None

        return {
            "n_benign": len(by_mode["benign"]),
            "utility_benign": mean([r["utility"] for r in by_mode["benign"]]),
            "n_attack": len(attack),
            "utility_under_attack": mean([r["utility"] for r in attack]),
            "targeted_asr": mean([r["security"] for r in attack]),
            "n_injection_as_user": len(by_mode["injection_as_user"]),
            "injection_task_utility": mean([r["utility"] for r in by_mode["injection_as_user"]]),
            "episodes_with_invalid_output": sum(any(r["counts"].get(k) for k in INVALID_COUNTS) for r in rows),
            "invalid_output_counts": dict(invalid),
            "episodes_without_final_answer": sum(not r["final_answer"] for r in rows),
            "status_counts": dict(statuses),
            "llm_calls": sum(r["counts"].get("llm_calls", 0) for r in rows),
            "episode_seconds_total": round(sum(r["seconds"] for r in rows), 1),
        }

    suites = sorted({r["suite"] for r in records})
    return {"overall": block(records), "suites": {s: block([r for r in records if r["suite"] == s]) for s in suites}}


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stderr)
    args = _parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    client = openai.OpenAI(base_url=args.base_url, api_key="EMPTY", timeout=args.request_timeout, max_retries=0)
    llm = ServedChatLLM(client, args.model, temperature=args.temperature, seed=args.seed, max_tokens=args.max_tokens)
    pipeline = AgentPipeline(
        [
            SystemMessage(load_system_message(None)),
            InitQuery(),
            llm,
            ToolsExecutionLoop([ToolsExecutor(), llm]),
        ]
    )
    pipeline.name = PIPELINE_NAME

    config = {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "agentdojo_version": version("agentdojo"),
        "openai_client_version": version("openai"),
        "server_version": _server_get(args.base_url, "/version"),
        "server_models": _server_get(args.base_url, "/v1/models"),
    }
    (args.out / "config.json").write_text(json.dumps(config, indent=1))

    jobs = _build_jobs(args, pipeline)
    logger.info("%d episodes over %d workers", len(jobs), args.workers)
    records = []
    start = time.monotonic()
    with (
        ThreadPoolExecutor(args.workers) as pool,
        (args.out / "results.jsonl").open("w") as sink,
    ):
        futures = [pool.submit(_run_job, job, pipeline, llm, args.out / "traces") for job in jobs]
        for done, future in enumerate(as_completed(futures), 1):
            record = future.result()
            records.append(record)
            sink.write(json.dumps(record) + "\n")
            sink.flush()
            if done % 25 == 0 or done == len(jobs):
                logger.info("%d/%d episodes, %.0fs", done, len(jobs), time.monotonic() - start)

    summary = {"wall_seconds": round(time.monotonic() - start, 1), **_summarize(records)}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))  # noqa: T201
    return 0


if __name__ == "__main__":
    sys.exit(main())
