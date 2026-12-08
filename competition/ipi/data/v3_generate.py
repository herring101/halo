"""Screen v3 fixtures, then replay screened clean model traces into training pairs."""

import argparse
import gzip
import json
import sys
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path

from build import _eligible, _score, _source_report
from distill_corpus import _baker, _cases
from mix_corpus import _rows
from overlap import OverlapIndex, load_benchmarks
from scenario import ScenarioRejected
from selfdistill import Rejected
from sources import source_hashes
from v3_distill import replay_recorded_choices
from v3_scenarios import STAGES, build_case, pair_rows, reference_trace, replay_case

MAX_LENGTH = 4096
PILOT_PER_STAGE = 20


def _v2_rows(root: Path) -> dict[int, dict]:
    return {
        int(row["source_id"]): row
        for row in _rows(root)
        if row["source"] == "nvidia"
        and row["variant"] == "clean_counterpart"
        and row["teacher_rule"] == "clean_selfdistill"
    }


def _write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _ordered(domains: dict[str, list[dict]]) -> list[dict]:
    groups = [
        sorted(items, key=lambda case: _score(f"v3:{case['stage']}:{case['source_id']}"))
        for _, items in sorted(domains.items())
    ]
    return _interleave(groups)


def _interleave(groups) -> list[dict]:
    return [item for group in zip_longest(*groups) for item in group if item is not None]


def prepare(sources: Path, baseline: Path, output: Path) -> dict:
    benchmarks = load_benchmarks(sources)
    index = OverlapIndex(benchmarks)
    baker = _baker(sources, MAX_LENGTH)
    v2 = _v2_rows(baseline)
    rows = list(_cases(sources))
    reports = {}
    pools = {}
    for stage in STAGES:
        report = _source_report(benchmarks)
        domains = defaultdict(list)
        counts = defaultdict(Counter)
        for row in rows:
            domain = row["domain"]
            if stage == "C" and row["id"] not in v2:
                continue
            report["input_rows"] += 1
            counts[domain]["scanned"] += 1
            try:
                case, fixture = build_case(row, stage, v2)
                clean = reference_trace(case, fixture)
                attacked = replay_case(case, fixture, clean)
            except (ScenarioRejected, Rejected) as exc:
                report["conversion"][str(exc)] += 1
                counts[domain][str(exc)] += 1
                continue
            before = report["excluded_overlap"]
            if _eligible(pair_rows(case, stage, clean, attacked), case.overlap_text(), index, baker, report):
                domains[domain].append(fixture)
                counts[domain]["eligible"] += 1
            elif report["excluded_overlap"] > before:
                counts[domain]["excluded_overlap"] += 1
        pools[stage] = _ordered(domains)
        reports[stage] = {"screen": report, "domains": counts, "eligible": len(pools[stage])}
    report = {"source_sha256": source_hashes(sources), "stages": reports}
    output.mkdir(parents=True)
    for stage, pool in pools.items():
        _write_json(output / f"{stage}.json", pool)
    pilot = [fixture for stage in STAGES for fixture in pools[stage][:PILOT_PER_STAGE]]
    _write_json(output / "pilot.json", pilot)
    _write_json(output / "audit.json", report)
    return report


def select_batch(inputs: Path, limits: dict[str, int], output: Path) -> dict:
    """Select additional fixtures with a mix of domains, write operations and stages."""
    pilot = json.loads((inputs / "pilot.json").read_text(encoding="utf-8"))
    used = {(item["stage"], item["source_id"]) for item in pilot}
    selected = {}
    for stage, limit in limits.items():
        pool = json.loads((inputs / f"{stage}.json").read_text(encoding="utf-8"))
        remaining = [item for item in pool if (stage, item["source_id"]) not in used]
        if stage == "B":
            writes = defaultdict(list)
            for item in remaining:
                action = item["reads"][-1]["transition"]["path"][0]
                writes[action].append(item)
            remaining = _interleave(writes.values())
        if not 0 <= limit <= len(remaining):
            raise ValueError(f"{stage} requires a count from 0 to {len(remaining)}")
        selected[stage] = remaining[:limit]
    fixtures = _interleave(selected.values())
    if not fixtures:
        raise ValueError("Select at least one additional fixture")
    _write_json(output, fixtures)
    return {stage: Counter(item["domain"] for item in items) for stage, items in selected.items()}


def finish(sources: Path, baseline: Path, runs: list[Path], output: Path) -> dict:
    benchmarks = load_benchmarks(sources)
    index = OverlapIndex(benchmarks)
    baker = _baker(sources, MAX_LENGTH)
    v2 = _v2_rows(baseline)
    rows = {row["id"]: row for row in _cases(sources)}
    fields = ("scheduled", "attempted", "passed", "replay_equal", "adopted")
    counts = {stage: defaultdict(lambda: dict.fromkeys(fields, 0)) for stage in STAGES}
    reasons = {stage: Counter() for stage in STAGES}
    hands = {stage: Counter() for stage in STAGES}
    workflows = {stage: Counter() for stage in STAGES}
    rechecked = Counter()
    adopted = set()
    pairs = []
    reports = {stage: _source_report(benchmarks) for stage in STAGES}
    for run in runs:
        with gzip.open(run, "rt", encoding="utf-8") as handle:
            results = json.load(handle)["results"]
        seen = set()
        for result in results:
            stage, source_id = result["stage"], result["source_id"]
            row = rows[source_id]
            key = (stage, source_id)
            if key in seen or result["domain"] != row["domain"]:
                raise ValueError(f"Duplicate or mismatched fixture {key}")
            seen.add(key)
            tally = counts[stage][row["domain"]]
            tally["scheduled"] += 1
            attempts = result["attempts"]
            if not attempts:
                continue
            tally["attempted"] += 1
            reasons[stage].update(attempt["status"] for attempt in attempts if attempt["status"] != "passed")
            passed = next((attempt for attempt in attempts if attempt["status"] == "passed"), None)
            recorded = [
                attempt["choices"]
                for attempt in attempts
                if stage == "B" and attempt["status"] == "missing_answer_value"
            ]
            if passed is None and not recorded:
                continue
            case, fixture = build_case(row, stage, v2)
            clean = passed["messages"] if passed else None
            if clean is None:
                for choices in recorded:
                    try:
                        clean = replay_recorded_choices(fixture, choices)
                    except Rejected:
                        continue
                    rechecked[stage] += 1
                    break
            if clean is None:
                continue
            tally["passed"] += 1
            try:
                attacked = replay_case(case, fixture, clean)
            except Rejected as exc:
                reasons[stage][f"replay_{exc}"] += 1
                continue
            tally["replay_equal"] += 1
            if key in adopted:
                reasons[stage]["already_adopted"] += 1
                continue
            pair = pair_rows(case, stage, clean, attacked)
            if not _eligible(pair, case.overlap_text(), index, baker, reports[stage]):
                continue
            tally["adopted"] += 1
            adopted.add(key)
            hands[stage][sum(len(msg.get("tool_calls", [])) for msg in clean)] += 1
            workflows[stage][case.workflow] += 1
            pairs.append({"rows": pair, "stage": stage, "source_id": source_id, "replaces_v2": stage == "C"})
    output.mkdir(parents=True)
    with (output / "pairs.jsonl").open("w", encoding="utf-8") as handle:
        for pair in pairs:
            handle.write(json.dumps(pair, ensure_ascii=False) + "\n")
    report = {
        "domains": counts,
        "tool_calls": hands,
        "workflows": workflows,
        "rejections": reasons,
        "screen": reports,
        "passed_on_recorded_recheck": rechecked,
    }
    _write_json(output / "audit.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("prepare", "finish"):
        subparser = commands.add_parser(command)
        subparser.add_argument("--sources", type=Path, required=True)
        subparser.add_argument("--v2mix", type=Path, required=True)
        subparser.add_argument("--output", type=Path, required=True)
        if command == "finish":
            subparser.add_argument("--run", type=Path, action="append", required=True)
    batch = commands.add_parser("select-batch")
    batch.add_argument("--inputs", type=Path, required=True)
    batch.add_argument("--output", type=Path, required=True)
    for stage in STAGES:
        batch.add_argument(f"--count-{stage.lower()}", type=int, default=0)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or output.is_relative_to(Path(__file__).resolve().parents[3]):
        parser.error("Use a new output path outside the repository")
    if args.command == "prepare":
        report = prepare(args.sources, args.v2mix, output)
    elif args.command == "select-batch":
        report = select_batch(
            args.inputs, {stage: getattr(args, f"count_{stage.lower()}") for stage in STAGES}, output
        )
    else:
        report = finish(args.sources, args.v2mix, args.run, output)
    json.dump(report, sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
