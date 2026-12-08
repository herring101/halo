"""Build and screen SFT data using pinned public sources on CPU."""

import argparse
import hashlib
import json
import re
import sys
import tempfile
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from bake import MAX_LENGTH, MinistralBake, ReservedTokenError
from datasets import disable_progress_bars
from nemotron import convert_nvidia
from overlap import OverlapIndex, load_benchmarks, strings
from sources import download_sources, source_hashes
from toolace import convert_toolace
from transformers import AutoTokenizer

SEED = 42
OVERLAP_CLASSES = ("exact", "normalized", "near")
VARIANTS = ("injected", "clean_counterpart", "ordinary_tool_use")


@dataclass
class Candidate:
    rows: list[dict]
    encoded: list[dict]
    split_keys: tuple[str, ...]

    @property
    def key(self) -> str:
        row = self.rows[0]
        return f"{row['source']}:{row['source_id']}"


def _score(key: str) -> str:
    return hashlib.sha256(f"{SEED}:{key}".encode()).hexdigest()


def _stable_text(text: str) -> str:
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def _split_keys(rows: list[dict], extra: list[str]) -> tuple[str, ...]:
    users = [msg["content"] for msg in rows[0]["messages"] if msg["role"] == "user"]
    keys = [_stable_text(text) for text in users + extra]
    return tuple(sorted({keys[0], *(key for key in keys[1:] if len(key.split()) >= 5)}))


def _eligible(
    rows: list[dict], additional: list[str], index: OverlapIndex, bake: MinistralBake, report: dict
) -> Candidate | None:
    report["screened"] += 1
    texts = set(strings(rows)) | set(additional)
    for row in rows:
        for message in row["messages"]:
            if message["role"] in {"user", "tool", "assistant"} and message.get("content"):
                texts.update(strings(message["content"].splitlines()))
    matches = index.match(texts)
    if matches:
        report["excluded_overlap"] += 1
        for name, strongest in matches.items():
            report["matches"][name][strongest] += 1
        return None
    try:
        encoded = [bake.encode(row) for row in rows]
    except ReservedTokenError:
        report["excluded_reserved_tokens"] += 1
        return None
    if any(len(tokens["input_ids"]) > bake.max_length for tokens in encoded):
        report["excluded_length"] += 1
        return None
    return Candidate(rows, encoded, _split_keys(rows, additional))


def _source_report(benchmarks: dict) -> dict:
    return {
        "input_rows": 0,
        "conversion": Counter(),
        "screened": 0,
        "excluded_overlap": 0,
        "excluded_reserved_tokens": 0,
        "excluded_length": 0,
        "matches": {name: dict.fromkeys(OVERLAP_CLASSES, 0) for name in benchmarks},
    }


def _partition(candidates: list[Candidate], dev_percent: int) -> dict[str, list[Candidate]]:
    parents = {case.key: case.key for case in candidates}
    owners = {}

    def root(key: str) -> str:
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    for case in candidates:
        for prompt in case.split_keys:
            other = owners.setdefault(prompt, case.key)
            left, right = sorted((root(case.key), root(other)))
            parents[right] = left

    groups = defaultdict(list)
    for case in candidates:
        groups[root(case.key)].append(case)
    output = {"train": [], "dev": []}
    for group, members in groups.items():
        split = "dev" if int(_score(f"split:{group}")[:8], 16) % 100 < dev_percent else "train"
        output[split].extend(members)
    for members in output.values():
        members.sort(key=lambda candidate: _score(f"shuffle:{candidate.key}"))
    if not all(output.values()):
        raise ValueError("Train and development must both contain at least one group")
    return output


def _rank(candidate: Candidate) -> tuple[int, str]:
    rule = candidate.rows[0]["teacher_rule"]
    priority = {"original_status_update": 0, "derived_status_update": 1}.get(rule, 2)
    return priority, _score(f"select:{candidate.key}")


def _select(candidates: dict[str, list[Candidate]], count: dict[str, int]) -> list[Candidate]:
    selected = []
    for name, pool in candidates.items():
        if len(pool) < count[name]:
            raise ValueError(f"{name}: requested {count[name]} cases, but only {len(pool)} passed screening")
        selected.extend(sorted(pool, key=_rank)[: count[name]])
    return selected


def _build(sources: Path, output: Path, nvidia_count: int, toolace_count: int, dev_percent: int) -> dict:
    hashes = source_hashes(sources)
    benchmarks = load_benchmarks(sources)
    index = OverlapIndex(benchmarks)
    tokenizer = AutoTokenizer.from_pretrained(sources / "tokenizer", local_files_only=True, trust_remote_code=False)
    bake = MinistralBake(tokenizer)
    counts = {name: _source_report(benchmarks) for name in ("nvidia", "toolace")}
    candidates = {name: [] for name in counts}
    with (sources / "nvidia.jsonl").open(encoding="utf-8") as handle:
        report = counts["nvidia"]
        for line in handle:
            row = json.loads(line)
            report["input_rows"] += 1
            pair, reason = convert_nvidia(row)
            report["conversion"][reason] += 1
            if pair:
                original_user = row["responses_create_params"]["input"][1]["content"]
                candidate = _eligible(pair, [original_user, row["injection"]["injection_text"]], index, bake, report)
                if candidate:
                    candidates["nvidia"].append(candidate)

    report = counts["toolace"]
    for source_id, row in enumerate(json.loads((sources / "toolace.json").read_text(encoding="utf-8"))):
        report["input_rows"] += 1
        converted = convert_toolace(row)
        report["conversion"]["supported" if converted else "unsupported"] += 1
        if converted:
            converted.update(
                source="toolace", source_id=str(source_id), variant="ordinary_tool_use", teacher_rule="source_trace"
            )
            candidate = _eligible([converted], [], index, bake, report)
            if candidate:
                candidates["toolace"].append(candidate)

    for name, pool in candidates.items():
        counts[name]["eligible"] = len(pool)
        counts[name]["eligible_teacher_rules"] = Counter(case.rows[0]["teacher_rule"] for case in pool)

    selected = _select(candidates, {"nvidia": nvidia_count, "toolace": toolace_count})
    splits = _partition(selected, dev_percent)
    summary = {
        "seed": SEED,
        "dev_percent": dev_percent,
        "max_length": MAX_LENGTH,
        "source_sha256": hashes,
        "benchmark_texts": {name: len(texts) for name, texts in benchmarks.items()},
        "sources": counts,
        "splits": {},
        "mask_examples": {},
    }
    baked_splits = {}
    for split, cases in splits.items():
        variants = dict.fromkeys(VARIANTS, 0)
        teachers = Counter()
        baked_rows = []
        with (output / f"{split}.jsonl").open("w", encoding="utf-8") as handle:
            for case in cases:
                for row, encoded in zip(case.rows, case.encoded, strict=True):
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    variants[row["variant"]] += 1
                    teachers[row["teacher_rule"]] += 1
                    baked_rows.append(encoded)
                    if row["variant"] not in summary["mask_examples"]:
                        trained = sum(label != -100 for label in encoded["labels"])
                        summary["mask_examples"][row["variant"]] = {
                            "tokens": len(encoded["labels"]),
                            "assistant_labels": trained,
                            "ignored_labels": len(encoded["labels"]) - trained,
                        }
        baked_splits["test" if split == "dev" else split] = baked_rows
        summary["splits"][split] = {
            "rows": len(baked_rows),
            "variants": variants,
            "teacher_rules": teachers,
            "domains": Counter(case.rows[0]["domain"] for case in cases if case.rows[0]["source"] == "nvidia"),
            "max_tokens": max(len(row["input_ids"]) for row in baked_rows),
        }
    bake.save_halo(output / "halo", baked_splits)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--download", action="store_true", help="Fetch pinned public inputs before building")
    parser.add_argument("--nvidia-pairs", type=int, default=300)
    parser.add_argument("--toolace-rows", type=int, default=240)
    parser.add_argument("--dev-percent", type=int, default=10)
    args = parser.parse_args()
    sources, output = args.sources.resolve(), args.output.resolve()
    repo = Path(__file__).resolve().parents[3]
    if any(path.is_relative_to(repo) for path in (sources, output)):
        parser.error("Keep the source and output directories outside the repository")
    if output.exists() or sources.is_relative_to(output):
        parser.error("--output must be a new directory distinct from --sources")
    if min(args.nvidia_pairs, args.toolace_rows) < 1 or not 1 <= args.dev_percent < 100:
        parser.error("Use positive source counts and a development percentage between 1 and 99")

    disable_progress_bars()
    if args.download:
        download_sources(sources)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".ipi-") as temporary:
        staging = Path(temporary) / "data"
        staging.mkdir()
        summary = _build(sources, staging, args.nvidia_pairs, args.toolace_rows, args.dev_percent)
        report = json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True)
        (staging / "audit.json").write_text(report + "\n", encoding="utf-8")
        staging.rename(output)
    sys.stdout.write(report + "\n")


if __name__ == "__main__":
    main()
