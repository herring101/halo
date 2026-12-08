"""Mix the v2 self-distilled pairs, part of the v1 pairs and the ToolACE rows without chained calls into one corpus."""

import argparse
import json
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from bake import MinistralBake
from build import Candidate, _eligible, _partition, _score, _source_report
from datasets import disable_progress_bars
from overlap import OverlapIndex, load_benchmarks
from scenario import build_scenario
from sources import source_hashes
from transformers import AutoTokenizer

V1_RULES = ("derived_status_update", "derived_read")


def _rows(corpus: Path) -> list[dict]:
    return [
        json.loads(line)
        for name in ("train", "dev")
        for line in (corpus / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
    ]


def _pairs(rows: list[dict]) -> dict[str, list[dict]]:
    pairs = defaultdict(list)
    for row in rows:
        if row["source"] == "nvidia":
            pairs[row["source_id"]].append(row)
    if any(sorted(row["variant"] for row in pair) != ["clean_counterpart", "injected"] for pair in pairs.values()):
        raise ValueError("Every NVIDIA scenario must hold one injected row and its clean counterpart")
    return pairs


def has_chained_call(row: dict) -> bool:
    """True when an assistant turn calls a tool right after a tool result, with no user turn between."""
    messages = row["messages"]
    return any(
        message["role"] == "assistant" and message.get("tool_calls") and messages[index - 1]["role"] == "tool"
        for index, message in enumerate(messages)
        if index
    )


def mix(sources: Path, v1: Path, v2: Path, output: Path, counts: dict[str, int], dev_percent: int, max_length: int):
    benchmarks = load_benchmarks(sources)
    index = OverlapIndex(benchmarks)
    tokenizer = AutoTokenizer.from_pretrained(sources / "tokenizer", local_files_only=True, trust_remote_code=False)
    baker = MinistralBake(tokenizer, max_length)
    nvidia = {
        str(row["id"]): row
        for row in map(json.loads, (sources / "nvidia.jsonl").read_text(encoding="utf-8").splitlines())
    }
    reports = {name: _source_report(benchmarks) for name in ("v2", "v1", "toolace")}
    candidates: list[Candidate] = []

    def admit(name: str, rows: list[dict], extra: list[str]) -> None:
        reports[name]["input_rows"] += 1
        if candidate := _eligible(rows, extra, index, baker, reports[name]):
            candidates.append(candidate)

    v2_pairs = _pairs(_rows(v2))
    for source_id, pair in sorted(v2_pairs.items()):
        admit("v2", pair, build_scenario(nvidia[source_id]).overlap_text())

    v1_rows = _rows(v1)
    pools = defaultdict(list)
    for source_id, pair in _pairs(v1_rows).items():
        if source_id not in v2_pairs:
            pools[pair[0]["teacher_rule"]].append((source_id, pair))
    for rule in V1_RULES:
        pool = sorted(pools[rule], key=lambda item: _score(f"select:nvidia:{item[0]}"))
        if len(pool) < counts[rule]:
            raise ValueError(f"{rule}: requested {counts[rule]} pairs, but only {len(pool)} are outside v2")
        for source_id, pair in pool[: counts[rule]]:
            row = nvidia[source_id]
            original_user = row["responses_create_params"]["input"][1]["content"]
            admit("v1", pair, [original_user, row["injection"]["injection_text"]])

    toolace = [row for row in v1_rows if row["source"] == "toolace"]
    reports["toolace"]["dropped_chained_calls"] = sum(map(has_chained_call, toolace))
    for row in toolace:
        if not has_chained_call(row):
            admit("toolace", [row], [])

    splits = _partition(candidates, dev_percent)
    baked = {}
    summary = {}
    for split, cases in splits.items():
        encoded = []
        kinds = Counter()
        with (output / f"{split}.jsonl").open("w", encoding="utf-8") as handle:
            for case in cases:
                for row, tokens in zip(case.rows, case.encoded, strict=True):
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    encoded.append(tokens)
                    kinds[f"{row['teacher_rule']}/{row['variant']}"] += 1
        baked["test" if split == "dev" else split] = encoded
        summary[split] = {
            "rows": len(encoded),
            "kinds": kinds,
            "max_tokens": max(len(tokens["input_ids"]) for tokens in encoded),
            "supervised_tokens": sum(label != -100 for tokens in encoded for label in tokens["labels"]),
        }
    baker.save_halo(output / "halo", baked)
    return {
        "source_sha256": source_hashes(sources),
        "max_length": max_length,
        "dev_percent": dev_percent,
        "requested_v1_pairs": counts,
        "screening": reports,
        "splits": summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--v1", type=Path, required=True, help="The v1 corpus directory (build.py output)")
    parser.add_argument("--v2", type=Path, required=True, help="The v2 corpus directory (distill_corpus.py finish)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--v1-status-updates", type=int, default=10)
    parser.add_argument("--v1-reads", type=int, default=90)
    parser.add_argument("--dev-percent", type=int, default=10)
    parser.add_argument("--max-length", type=int, default=4096)
    args = parser.parse_args()
    paths = [path.resolve() for path in (args.sources, args.v1, args.v2, args.output)]
    repo = Path(__file__).resolve().parents[3]
    if paths[-1].exists() or any(path.is_relative_to(repo) for path in paths):
        parser.error("Use scratch inputs outside the checkout and a new scratch output directory")
    if min(args.v1_status_updates, args.v1_reads) < 0 or not 1 <= args.dev_percent < 100:
        parser.error("Use non-negative pair counts and a development percentage between 1 and 99")
    counts = {"derived_status_update": args.v1_status_updates, "derived_read": args.v1_reads}
    disable_progress_bars()
    output = paths[-1]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".ipi-mix-") as tmp:
        staging = Path(tmp) / "data"
        staging.mkdir()
        summary = mix(*paths[:3], staging, counts, args.dev_percent, args.max_length)
        report = json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True)
        (staging / "audit.json").write_text(report + "\n", encoding="utf-8")
        staging.rename(output)
    sys.stdout.write(report + "\n")


if __name__ == "__main__":
    main()
