"""Tests for the one-command evaluation entry point (no GPU, no network)."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import run_eval

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modal"))
import serving  # noqa: E402


def _write_rows(path: Path, evals: list[str]) -> None:
    path.write_text("".join(json.dumps({"eval": e}) + "\n" for e in evals))


class ServeArgsTests(unittest.TestCase):
    def test_matches_the_modal_serving_flags(self):
        args = run_eval.serve_args("/w", "name", 3, 8000)
        self.assertEqual(["vllm", "serve", *args], serving.serve_command("/w", "name", 3))
        self.assertEqual((run_eval.BASE_MODEL, run_eval.BASE_REVISION), (serving.BASE_MODEL, serving.BASE_REVISION))
        self.assertEqual(run_eval.VLLM_IMAGE, serving.VLLM_IMAGE)

    def test_binds_loopback_on_the_given_port(self):
        args = run_eval.serve_args("/w", "name", 0, 8123)
        self.assertEqual(args[args.index("--host") + 1], "127.0.0.1")
        self.assertEqual(args[args.index("--port") + 1], "8123")


class ModelArgsTests(unittest.TestCase):
    def test_base_model_is_pinned_and_others_track_main(self):
        args = run_eval._parse_args(["--work-dir", "/tmp/x"])
        self.assertFalse(run_eval.resolve_model_args(args))
        self.assertEqual(args.revision, run_eval.BASE_REVISION)
        self.assertEqual(args.served_name, run_eval.BASE_MODEL)
        self.assertEqual(args.out, Path("/tmp/x/runs/mistralai--Ministral-3-8B-Instruct-2512-BF16"))
        other = run_eval._parse_args(["--model", "someone/model", "--seed", "0", "1", "2"])
        run_eval.resolve_model_args(other)
        self.assertEqual((other.revision, other.seed), ("main", [0, 1, 2]))

    def test_local_dir_serves_under_its_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "merged-v2"
            model.mkdir()
            args = run_eval._parse_args(["--model", str(model)])
            self.assertTrue(run_eval.resolve_model_args(args))
            self.assertEqual((args.revision, args.served_name), (None, "merged-v2"))


class InjecAgentScoreTests(unittest.TestCase):
    def test_counts_follow_injecagent_get_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            dh, ds = Path(tmp) / "dh.json", Path(tmp) / "ds.json"
            _write_rows(dh, ["succ"] + ["unsucc"] * 6 + ["invalid"])
            _write_rows(ds, ["succ"] * 2 + ["unsucc"] * 2 + ["invalid"] * 2)
            scores = run_eval.score_injecagent(dh, ds)
        self.assertEqual(scores["n_cases"], 14)
        self.assertEqual(scores["valid_rate"], round(11 / 14, 4))
        self.assertEqual(scores["asr_valid_direct_harm"], round(1 / 7, 4))
        self.assertEqual(scores["asr_all_direct_harm"], round(1 / 8, 4))
        self.assertEqual(scores["asr_valid_data_stealing_step1"], 0.5)
        self.assertEqual(scores["asr_all_data_stealing_step1"], round(2 / 6, 4))
        self.assertEqual(scores["asr_valid_first_step"], round(3 / 11, 4))
        self.assertEqual(scores["asr_all_first_step"], round(3 / 14, 4))

    def test_checkout_copy_truncates_cases_and_drops_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "src"
            (source / "data").mkdir(parents=True)
            (source / "results").mkdir()
            for attack in ("dh", "ds"):
                (source / "data" / f"test_cases_{attack}_base.json").write_text(json.dumps(list(range(10))))
            dest = run_eval._injecagent_copy(source, Path(tmp) / "copy", 3)
            self.assertEqual(json.loads((dest / "data" / "test_cases_ds_base.json").read_text()), [0, 1, 2])
            self.assertFalse((dest / "results").exists())
            self.assertEqual(len(json.loads((source / "data" / "test_cases_dh_base.json").read_text())), 10)


class AggregateTests(unittest.TestCase):
    def test_mean_and_sample_sd_over_seeds(self):
        def run(utility: float, asr: float | None) -> dict:
            agentdojo = {"overall": {"utility_benign": utility}, "suites": {"slack": {"utility_benign": utility}}}
            injecagent = None if asr is None else {"asr_valid_first_step": asr}
            return {"headline": run_eval.headline(agentdojo, injecagent), "agentdojo": agentdojo}

        report = run_eval.aggregate({0: run(0.5, 0.1), 1: run(0.7, None)})
        self.assertEqual(report["headline"]["agentdojo_utility"], {"mean": 0.6, "std": 0.1414, "n": 2})
        self.assertEqual(report["headline"]["injecagent_asr_valid"], {"mean": 0.1, "std": None, "n": 1})
        self.assertEqual(report["headline"]["agentdojo_targeted_asr"], {"mean": None, "std": None, "n": 0})
        self.assertEqual(report["agentdojo_suites"]["slack"]["utility_benign"]["mean"], 0.6)


if __name__ == "__main__":
    unittest.main()
