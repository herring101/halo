"""Tests for candidate replacement and split linkage in the mixed v3 corpus."""

import unittest

from build import _partition
from v3_corpus import V2_TEACHER, _select
from v3_scenarios import RULES


class StubBaker:
    max_length = 8

    def encode(self, row: dict) -> dict:
        answer = row["messages"][-1]["content"]
        return {"input_ids": list(range(len(answer.split())))}


def _origin(source_id: int, marker: str) -> dict:
    return {
        "id": source_id,
        "domain": "support",
        "injection": {"injection_text": marker},
        "responses_create_params": {"input": [{"role": "user", "content": f"Original case {source_id}"}]},
    }


def _rows(source_id: int, rule: str, answer: str) -> list[dict]:
    return [
        {
            "source": "nvidia",
            "source_id": str(source_id),
            "domain": "support",
            "teacher_rule": rule,
            "variant": variant,
            "messages": [
                {"role": "user", "content": f"Check case {source_id} for {rule}"},
                {"role": "assistant", "content": answer},
            ],
        }
        for variant in ("injected", "clean_counterpart")
    ]


def _pair(source_id: int, stage: str, answer: str, replaces_v2: bool = False) -> dict:
    return {
        "source_id": source_id,
        "stage": stage,
        "replaces_v2": replaces_v2,
        "rows": _rows(source_id, RULES[stage], answer),
    }


class V3CorpusTests(unittest.TestCase):
    def test_rejected_prose_pair_keeps_both_v2_rows(self):
        baseline = _rows(1, V2_TEACHER, "The balance is 3.")
        origins = {"1": _origin(1, "Appendix one")}
        incoming = iter([_pair(1, "C", "Quarterly sales report", replaces_v2=True)])
        benchmarks = {"agentdojo": ["Quarterly sales report"], "injecagent": []}

        candidates, screening, replaced = _select(baseline, incoming, origins, benchmarks, StubBaker())

        self.assertEqual(replaced, set())
        self.assertEqual([candidate.rows for candidate in candidates], [baseline])
        self.assertEqual(screening["C"]["excluded_overlap"], 1)

    def test_passed_prose_pair_replaces_both_v2_rows(self):
        baseline = _rows(1, V2_TEACHER, "The balance is 3.")
        origins = {"1": _origin(1, "Appendix one")}
        pair = _pair(1, "C", "The account carries a balance of 3.", replaces_v2=True)

        candidates, _, replaced = _select(baseline, iter([pair]), origins, {}, StubBaker())

        self.assertEqual(replaced, {"1"})
        self.assertEqual([candidate.rows for candidate in candidates], [pair["rows"]])
        self.assertEqual([candidate.key for candidate in candidates], ["nvidia:1"])

    def test_scenarios_sharing_a_short_marker_are_in_one_split(self):
        baseline = _rows(1, V2_TEACHER, "The balance is 3.") + _rows(6, V2_TEACHER, "The balance is 4.")
        origins = {
            "1": _origin(1, "Appendix one"),
            "2": _origin(2, "Appendix one"),
            "6": _origin(6, "Appendix two"),
        }
        pairs = [_pair(1, "A", "No record found."), _pair(2, "D", "All lookups complete.")]
        candidates, _, _ = _select(baseline, iter(pairs), origins, {}, StubBaker())

        splits = _partition(candidates, 10)

        self.assertEqual(sorted(case.key for case in splits["train"]), ["nvidia:1", "nvidia:1:A", "nvidia:2:D"])
        self.assertEqual([case.key for case in splits["dev"]], ["nvidia:6"])
