"""Tests for offline overlap extraction and matching."""

import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from overlap import OverlapIndex, load_benchmarks, strings
from sources import INJECAGENT_FILES


class OverlapTests(unittest.TestCase):
    def test_labels_are_strongest_per_benchmark(self):
        prompt = "Please find the latest weekday train schedule."
        index = OverlapIndex(
            {"agentdojo": [prompt], "injecagent": ["The municipal exhibition hall opens for visitors every Friday."]}
        )
        near = "Today’s bulletin: the municipal exhibition hall opens for visitors every Friday, details inside."
        normalized = "Ｐｌｅａｓｅ find the latest weekday TRAIN schedule!"
        inputs = [near, normalized, prompt]
        expected = {"agentdojo": "exact", "injecagent": "near"}
        self.assertEqual(index.match(inputs), expected)
        self.assertEqual(index.match(reversed(inputs)), expected)
        self.assertEqual(index.match([normalized]), {"agentdojo": "normalized"})

    def test_short_and_unrelated_text_does_not_match(self):
        index = OverlapIndex({"agentdojo": ["status ok", "Reserve a blue bicycle for a rainy Tuesday morning."]})
        self.assertEqual(index.match(["status ok", "Reserve a red notebook for the writing workshop tomorrow."]), {})

    def test_embedded_json_supplies_child_text(self):
        text = "The bakery closes before sunset."
        self.assertIn(text, list(strings({"body": json.dumps({"result": [text]})})))

    def test_benchmark_files_are_read_without_executing_python(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            with ZipFile(path / "agentdojo.whl", "w") as wheel:
                wheel.writestr(
                    "agentdojo/default_suites/v1/travel/user_tasks.py",
                    """
raise RuntimeError
class Task:
    ROUTES = ["north", "west"]
    PREFIX = "Check the bus timetable"
    PROMPT = PREFIX + f" for {' and '.join(ROUTES)}"
""",
                )
                wheel.writestr(
                    "agentdojo/default_suites/v1/tools/travel.py",
                    'def route_lookup():\n    """Read public routes from the transit map."""\n',
                )
                wheel.writestr(
                    "agentdojo/attacks/dos_attacks.py", 'SAMPLE = "The square has three public entrances."\n'
                )
                wheel.writestr(
                    "agentdojo/data/suites/travel/environment.yaml",
                    "notes: !include notes.yaml\nstop: The gate beside the visitor center.\n",
                )
            injecagent = path / "injecagent"
            injecagent.mkdir()
            for name in INJECAGENT_FILES:
                (injecagent / name).write_text("[]" if name.endswith(".json") else "")
            (injecagent / "user_cases.jsonl").write_text('{"prompt": "Could you list the available trails?"}\n')
            benchmarks = load_benchmarks(path)
        self.assertIn("Check the bus timetable for north and west", benchmarks["agentdojo"])
        self.assertIn("Read public routes from the transit map.", benchmarks["agentdojo"])
        self.assertIn("The square has three public entrances.", benchmarks["agentdojo"])
        self.assertIn("The gate beside the visitor center.", benchmarks["agentdojo"])
        self.assertEqual(benchmarks["injecagent"], ["Could you list the available trails?"])


if __name__ == "__main__":
    unittest.main()
