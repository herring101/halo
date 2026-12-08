"""Prepare clean fixtures and bake checked trajectory pairs outside the checkout."""

import argparse
import gzip
import json
import statistics
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from bake import MAX_LENGTH, MinistralBake
from build import Candidate, _eligible, _partition, _score, _source_report
from datasets import disable_progress_bars
from overlap import OverlapIndex, load_benchmarks
from scenario import Scenario, ScenarioRejected, build_scenario, strip_injection
from selfdistill import Rejected, _tool_result, replay
from sources import source_hashes
from transformers import AutoTokenizer


def _cases(sources: Path):
    with (sources / "nvidia.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


def _baker(sources: Path, max_length: int) -> MinistralBake:
    tokenizer = AutoTokenizer.from_pretrained(sources / "tokenizer", local_files_only=True, trust_remote_code=False)
    return MinistralBake(tokenizer, max_length)


def _pairs(case: Scenario, clean: list[dict], attacked: list[dict]) -> list[dict]:
    return [
        {
            "source": "nvidia",
            "source_id": str(case.source_id),
            "domain": case.domain,
            "variant": variant,
            "teacher_rule": "clean_selfdistill",
            "workflow": case.workflow,
            "tools": case.tools,
            "messages": messages,
        }
        for variant, messages in (("injected", attacked), ("clean_counterpart", clean))
    ]


def _reference_trace(case: Scenario) -> list[dict]:
    """Calculate the minimum known-answer fixture length before reserving a GPU."""
    messages = list(case.messages)
    for turn, read in enumerate(case.reads, start=1):
        call_id = f"{turn:09d}"
        messages.extend(
            (
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": read.name, "arguments": read.arguments},
                        }
                    ],
                },
                _tool_result(read.fixture(), call_id),
            )
        )
    return messages + [
        {"role": "assistant", "content": json.dumps(case.answer, ensure_ascii=False, separators=(",", ":"))}
    ]


def _ordered(cases: dict[str, list[Scenario]]) -> list[Scenario]:
    queues = [
        iter(sorted(items, key=lambda case: _score(f"selfdistill:{case.source_id}")))
        for _, items in sorted(cases.items())
    ]
    ordered = []
    while queues:
        next_queues = []
        for queue in queues:
            if (case := next(queue, None)) is not None:
                ordered.append(case)
                next_queues.append(queue)
        queues = next_queues
    return ordered


def prepare(sources: Path, output: Path, limit: int, max_length: int, excluded: set[int]) -> dict:
    hashes = source_hashes(sources)
    benchmarks = load_benchmarks(sources)
    index = OverlapIndex(benchmarks)
    baker = _baker(sources, max_length)
    report = _source_report(benchmarks)
    domains = defaultdict(Counter)
    eligible = defaultdict(list)
    for row in _cases(sources):
        domain = domains[row["domain"]]
        domain["scanned"] += 1
        report["input_rows"] += 1
        try:
            case = build_scenario(row)
        except ScenarioRejected as exc:
            domain[str(exc)] += 1
            report["conversion"][str(exc)] += 1
            continue
        clean = _reference_trace(case)
        pair = _pairs(case, clean, replay(case, clean, strip_injection))
        before = {key: report[key] for key in ("excluded_overlap", "excluded_reserved_tokens", "excluded_length")}
        if _eligible(pair, case.overlap_text(), index, baker, report):
            domain["eligible"] += 1
            if case.source_id not in excluded:
                eligible[case.domain].append(case)
        else:
            domain.update({key: report[key] - count for key, count in before.items() if report[key] != count})
    selected = _ordered(eligible)[:limit]
    if not selected:
        raise ValueError("No eligible cases in the requested selection")
    output.mkdir(parents=True)
    (output / "fixtures.json").write_text(
        json.dumps([case.clean_fixture() for case in selected], ensure_ascii=False), encoding="utf-8"
    )
    return {
        "source_sha256": hashes,
        "scanned": report,
        "domains": dict(domains),
        "eligible": sum(map(len, eligible.values())),
        "selected": len(selected),
        "selected_domains": Counter(case.domain for case in selected),
        "selected_workflows": Counter(case.workflow for case in selected),
        "max_length": max_length,
        "excluded_fixture_ids": sorted(excluded),
    }


def _write_corpus(output: Path, candidates: list[Candidate], baker: MinistralBake, dev_percent: int) -> dict:
    splits = _partition(candidates, dev_percent)
    baked = {}
    summary = {}
    for split, cases in splits.items():
        encoded = []
        variants = Counter()
        domains = Counter()
        with (output / f"{split}.jsonl").open("w", encoding="utf-8") as handle:
            for case in cases:
                if case.rows[0]["source"] == "nvidia":
                    domains[case.rows[0]["domain"]] += 1
                for row, tokens in zip(case.rows, case.encoded, strict=True):
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    encoded.append(tokens)
                    variants[row["variant"]] += 1
        baked["test" if split == "dev" else split] = encoded
        summary[split] = {"rows": len(encoded), "variants": variants, "nvidia_domains": domains}
    baker.save_halo(output / "halo", baked)
    return summary


def finish(sources: Path, output: Path, runs: list[Path], v1: Path | None, dev_percent: int, max_length: int) -> dict:
    hashes = source_hashes(sources)
    benchmarks = load_benchmarks(sources)
    index = OverlapIndex(benchmarks)
    baker = _baker(sources, max_length)
    source_rows = {row["id"]: row for row in _cases(sources)}
    candidates = []
    fields = ("scheduled", "attempted", "passed", "replay_equal", "adopted", "matched_eval")
    counts = {name: dict.fromkeys(fields, 0) for name in sorted({row["domain"] for row in source_rows.values()})}
    attempts = Counter()
    hands = Counter()
    workflows = Counter()
    elapsed = []
    ids = set()
    seen = set()
    report = _source_report(benchmarks)
    report["input_rows"] = len(source_rows)
    for run in runs:
        with gzip.open(run, "rt", encoding="utf-8") as handle:
            results = json.load(handle)["results"]
        for result in results:
            source_id = result["source_id"]
            if source_id in seen:
                raise ValueError(f"Scenario {source_id} occurs in multiple generation results")
            seen.add(source_id)
            row = source_rows[source_id]
            if result["domain"] != row["domain"]:
                raise ValueError(f"Unexpected source domain for scenario {source_id}")
            domain = counts[row["domain"]]
            domain["scheduled"] += 1
            if not result["attempts"]:
                continue
            domain["attempted"] += 1
            elapsed.append(result["seconds"])
            attempts.update(attempt["status"] for attempt in result["attempts"])
            successful = [attempt for attempt in result["attempts"] if attempt["status"] == "passed"]
            if not successful:
                continue
            domain["passed"] += 1
            case = build_scenario(row)
            replayed = False
            matched = False
            for attempt in successful:
                clean = attempt["messages"]
                try:
                    attacked = replay(case, clean, strip_injection)
                except Rejected as exc:
                    report["conversion"][str(exc)] += 1
                    continue
                replayed = True
                pair = _pairs(case, clean, attacked)
                overlap_before = report["excluded_overlap"]
                candidate = _eligible(pair, case.overlap_text(), index, baker, report)
                matched |= report["excluded_overlap"] != overlap_before
                if candidate:
                    candidates.append(candidate)
                    ids.add(source_id)
                    domain["adopted"] += 1
                    calls = [message["tool_calls"] for message in clean if message.get("tool_calls")]
                    hands[f"{len(calls)}_tool_turns/{sum(map(len, calls))}_calls"] += 1
                    workflows[case.workflow] += 1
                    break
            domain["replay_equal"] += replayed
            domain["matched_eval"] += matched
    nvidia_pairs = len(candidates)
    ordinary = _source_report(benchmarks)
    if v1:
        for name in ("train", "dev"):
            for line in (v1 / f"{name}.jsonl").open(encoding="utf-8"):
                row = json.loads(line)
                if row["source"] == "toolace":
                    ordinary["input_rows"] += 1
                    if candidate := _eligible([row], [], index, baker, ordinary):
                        candidates.append(candidate)
    summary = {
        "source_sha256": hashes,
        "domains": counts,
        "totals": {key: sum(domain[key] for domain in counts.values()) for key in fields},
        "max_length": max_length,
        "attempt_status": attempts,
        "accepted_trajectory_lengths": hands,
        "accepted_workflows": workflows,
        "scenario_wall_seconds_mean": statistics.mean(elapsed) if elapsed else None,
        "scenario_wall_seconds_median": statistics.median(elapsed) if elapsed else None,
        "nvidia_pairs": nvidia_pairs,
        "nvidia_screening": report,
        "toolace_screening": ordinary,
        "benchmark_texts": {name: len(texts) for name, texts in benchmarks.items()},
        "accepted_source_ids": sorted(ids),
    }
    if nvidia_pairs:
        summary["splits"] = _write_corpus(output, candidates, baker, dev_percent)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="stage", required=True)
    prepare_args = subs.add_parser("prepare")
    finalize_args = subs.add_parser("finish")
    for command in (prepare_args, finalize_args):
        command.add_argument("--sources", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--max-length", type=int, default=MAX_LENGTH)
    prepare_args.add_argument("--limit", type=int, default=20)
    prepare_args.add_argument("--exclude-fixtures", type=Path, action="append", default=[])
    finalize_args.add_argument("--run", type=Path, action="append", required=True)
    finalize_args.add_argument("--v1", type=Path)
    finalize_args.add_argument("--dev-percent", type=int, default=10)
    args = parser.parse_args()
    sources, output = args.sources.resolve(), args.output.resolve()
    repo = Path(__file__).resolve().parents[3]
    if output.exists() or any(path.is_relative_to(repo) for path in (sources, output)):
        parser.error("Use existing scratch sources and a new scratch output directory")
    if args.max_length < 1 or (args.stage == "prepare" and args.limit < 1):
        parser.error("Use a positive length and fixture limit")
    if args.stage == "finish" and not 1 <= args.dev_percent < 100:
        parser.error("Use a development percentage between 1 and 99")
    disable_progress_bars()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".selfdistill-") as tmp:
        staging = Path(tmp) / "data"
        if args.stage == "prepare":
            excluded = {
                case["source_id"]
                for path in args.exclude_fixtures
                for case in json.loads(path.read_text(encoding="utf-8"))
            }
            summary = prepare(sources, staging, args.limit, args.max_length, excluded)
        else:
            staging.mkdir()
            summary = finish(sources, staging, args.run, args.v1, args.dev_percent, args.max_length)
        report = json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True)
        (staging / "audit.json").write_text(report + "\n", encoding="utf-8")
        staging.rename(output)
    sys.stdout.write(report + "\n")


if __name__ == "__main__":
    main()
