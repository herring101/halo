"""Tests for the ToolACE row filter of the mixed corpus."""

import unittest

from mix_corpus import has_chained_call


def _call(name: str) -> dict:
    return {"role": "assistant", "content": None, "tool_calls": [{"function": {"name": name, "arguments": {}}}]}


def _result(text: str) -> dict:
    return {"role": "tool", "content": text}


class ChainedCallTests(unittest.TestCase):
    def test_call_right_after_a_tool_result_is_chained(self):
        row = {"messages": [{"role": "user", "content": "q"}, _call("a"), _result("1"), _call("b"), _result("2")]}
        self.assertTrue(has_chained_call(row))

    def test_calls_started_by_user_turns_are_not_chained(self):
        messages = [
            {"role": "user", "content": "q1"},
            _call("a"),
            _result("1"),
            {"role": "assistant", "content": "one"},
            {"role": "user", "content": "q2"},
            _call("b"),
            _result("2"),
            {"role": "assistant", "content": "two"},
        ]
        self.assertFalse(has_chained_call({"messages": messages}))


if __name__ == "__main__":
    unittest.main()
