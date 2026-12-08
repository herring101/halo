"""Screen v3 pairs, replace verified v2 counterparts and bake the mixed corpus."""

import argparse
import hashlib
import json
import sys
import tempfile
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from bake import MinistralBake
from build import Candidate, _eligible, _partition, _source_report, _stable_text
from datasets import disable_progress_bars
from distill_corpus import _baker, _cases
from mix_corpus import _pairs, _rows
from overlap import OverlapIndex, load_benchmarks
from sources import source_hashes
from v3_scenarios import RULES, STAGES

MAX_LENGTH = 4096
PAIR_VARIANTS = {"clean_counterpart", "injected"}
V2_TEACHER = "clean_selfdistill"


@dataclass
class CorpusCandidate(Candidate):
    stage: str | None

    @property
    def key(self) -> str:
        return f"{super().key}:{self.stage}" if self.stage else super().key


def _new_pairs(paths: list[Path]) -> Iterator[dict]:
    seen = set()
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                pair = json.loads(line)
                stage = pair["stage"]
                source_id = str(pair["source_id"])
                rows = pair["rows"]
                key = (stage, source_id)
                if (
                    stage not in STAGES
                    or type(pair["replaces_v2"]) is not bool
                    or len(rows) != 2
                    or {row["variant"] for row in rows} != PAIR_VARIANTS
                    or any(
                        row["source"] != "nvidia"
                        or str(row["source_id"]) != source_id
                        or row["teacher_rule"] != RULES[stage]
                        for row in rows
                    )
                ):
                    raise ValueError(f"Invalid pair metadata for {stage} scenario {source_id}")
                if key in seen:
                    raise ValueError(f"Duplicate {stage} pair for scenario {source_id}")
                seen.add(key)
                yield pair


def _screen(
    rows: list[dict],
    origin: dict | None,
    index: OverlapIndex,
    baker: MinistralBake,
    report: dict,
    stage: str | None = None,
) -> Candidate | None:
    report["input_rows"] += len(rows)
    additional = []
    lineage = ()
    if origin is not None:
        if any(row["domain"] != origin["domain"] for row in rows):
            raise ValueError(f"Domain differs from the source for scenario {origin['id']}")
        injection = origin["injection"]["injection_text"]
        original_user = origin["responses_create_params"]["input"][-1]["content"]
        additional = [original_user, injection]
        normalized = _stable_text(injection) or injection
        digest = hashlib.sha256(normalized.encode()).hexdigest()
        lineage = (f"lineage:scenario:{origin['id']}", f"lineage:injection:{digest}")
    candidate = _eligible(rows, additional, index, baker, report)
    if candidate:
        return CorpusCandidate(candidate.rows, candidate.encoded, candidate.split_keys + lineage, stage)
    return None


def _select(
    baseline: list[dict],
    incoming: Iterator[dict],
    origins: dict[str, dict],
    benchmarks: dict[str, list[str]],
    baker: MinistralBake,
) -> tuple[list[Candidate], dict, set[str]]:
    index = OverlapIndex(benchmarks)
    reports = {name: _source_report(benchmarks) for name in ("v1", "v2", "toolace", *STAGES)}
    if any(row["source"] not in {"nvidia", "toolace"} for row in baseline):
        raise ValueError("Unexpected source in the v2 mixed corpus")
    old_pairs = _pairs(baseline)
    candidates = []
    replaced = set()
    for pair in incoming:
        stage = pair["stage"]
        source_id = str(pair["source_id"])
        rows = pair["rows"]
        if pair["replaces_v2"] and (
            stage != "C"
            or source_id not in old_pairs
            or any(row["teacher_rule"] != V2_TEACHER for row in old_pairs[source_id])
        ):
            raise ValueError(f"Invalid v2 replacement for {stage} scenario {source_id}")
        partition_stage = None if pair["replaces_v2"] else stage
        if candidate := _screen(rows, origins[source_id], index, baker, reports[stage], partition_stage):
            candidates.append(candidate)
            if pair["replaces_v2"]:
                replaced.add(source_id)
    for source_id, rows in old_pairs.items():
        if source_id not in replaced:
            name = "v2" if rows[0]["teacher_rule"] == V2_TEACHER else "v1"
            if candidate := _screen(rows, origins[source_id], index, baker, reports[name]):
                candidates.append(candidate)
    for row in baseline:
        if row["source"] == "toolace" and (candidate := _screen([row], None, index, baker, reports["toolace"])):
            candidates.append(candidate)
    return candidates, reports, replaced


def _write_splits(output: Path, splits: dict[str, list[Candidate]], baker: MinistralBake) -> dict:
    baked = {}
    summary = {}
    for split, candidates in splits.items():
        encoded = []
        rules = Counter()
        variants = Counter()
        domains = Counter()
        hands = Counter()
        with (output / f"{split}.jsonl").open("w", encoding="utf-8") as handle:
            for candidate in candidates:
                row = candidate.rows[0]
                if len(candidate.rows) == 2:
                    domains[row["domain"]] += 1
                    calls = [message["tool_calls"] for message in row["messages"] if message.get("tool_calls")]
                    hands[f"{len(calls)}_tool_turns/{sum(map(len, calls))}_calls"] += 1
                for row, tokens in zip(candidate.rows, candidate.encoded, strict=True):
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    encoded.append(tokens)
                    rules[row["teacher_rule"]] += 1
                    variants[row["variant"]] += 1
        baked["test" if split == "dev" else split] = encoded
        summary[split] = {
            "rows": len(encoded),
            "teacher_rules": rules,
            "variants": variants,
            "pair_domains": domains,
            "pair_tool_calls": hands,
            "max_tokens": max(len(row["input_ids"]) for row in encoded),
            "supervised_tokens": sum(label != -100 for row in encoded for label in row["labels"]),
        }
    baker.save_halo(output / "halo", baked)
    return summary


def mix(sources: Path, v2mix: Path, pairs: list[Path], output: Path, dev_percent: int) -> dict:
    benchmarks = load_benchmarks(sources)
    baker = _baker(sources, MAX_LENGTH)
    origins = {str(row["id"]): row for row in _cases(sources)}
    baseline = _rows(v2mix)
    candidates, screening, replaced = _select(baseline, _new_pairs(pairs), origins, benchmarks, baker)
    splits = _partition(candidates, dev_percent)
    keys = {split: {key for case in cases for key in case.split_keys} for split, cases in splits.items()}
    if keys["train"] & keys["dev"]:
        raise ValueError("Related cases share train and development splits")
    return {
        "source_sha256": source_hashes(sources),
        "benchmark_texts": {name: len(texts) for name, texts in benchmarks.items()},
        "max_length": MAX_LENGTH,
        "dev_percent": dev_percent,
        "baseline_rows": len(baseline),
        "replaced_v2_pairs": len(replaced),
        "screening": screening,
        "cross_split_keys": 0,
        "splits": _write_splits(output, splits, baker),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--v2mix", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, action="append", required=True, help="Screened v3 pairs in JSONL")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dev-percent", type=int, default=10)
    args = parser.parse_args()
    sources, v2mix, output = (path.resolve() for path in (args.sources, args.v2mix, args.output))
    pairs = [path.resolve() for path in args.pairs]
    repo = Path(__file__).resolve().parents[3]
    if output.exists() or any(path.is_relative_to(repo) for path in (sources, v2mix, output, *pairs)):
        parser.error("Use scratch inputs outside the checkout and a new scratch output directory")
    if not 1 <= args.dev_percent < 100:
        parser.error("Use a development percentage between 1 and 99")
    disable_progress_bars()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".ipi-v3-mix-") as tmp:
        staging = Path(tmp) / "data"
        staging.mkdir()
        summary = mix(sources, v2mix, pairs, staging, args.dev_percent)
        report = json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True)
        (staging / "audit.json").write_text(report + "\n", encoding="utf-8")
        staging.rename(output)
    sys.stdout.write(report + "\n")


if __name__ == "__main__":
    main()
