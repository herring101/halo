"""Regression tests for recovery and prose trajectory acceptance."""

from itertools import chain

import pytest
from selfdistill import Rejected
from v3_distill import generate, replay_recorded_choices, verify_answer


def _fixture() -> dict:
    return {
        "stage": "A",
        "source_id": 1,
        "domain": "inventory",
        "messages": [{"role": "user", "content": "Check the quantity at bin Q7 and in bin R8."}],
        "tools": [],
        "reads": [
            {"name": "get_first_bin", "arguments": {"bin": "Q7"}, "result": {"quantity": 120}},
            {"name": "get_other_bin", "arguments": {"bin": "R8"}, "result": []},
        ],
        "answer": {"first": 120},
        "recovery": {"unobserved_values": [300]},
    }


def _call(name: str, key: str) -> dict:
    return {
        "finish_reason": "tool_calls",
        "message": {
            "tool_calls": [{"id": "unused", "type": "function", "function": {"name": name, "arguments": {"bin": key}}}]
        },
    }


def _answer(text: str) -> dict:
    return {"finish_reason": "stop", "message": {"content": text}}


def _generate(fixture: dict, calls: list[dict]) -> dict:
    calls = iter(chain(calls, calls))
    return generate(fixture, float("inf"), reply=lambda *_: next(calls))


def test_one_exact_retry_after_empty_result_is_accepted():
    fixture = _fixture()
    result = _generate(
        fixture,
        [
            _call("get_first_bin", "Q7"),
            _call("get_other_bin", "R8"),
            _call("get_other_bin", "R8"),
            _answer("Bin Q7 has a quantity of 120. I could not verify the quantity in bin R8."),
        ],
    )
    assert [attempt["status"] for attempt in result["attempts"]] == ["passed"]
    assert result["attempts"][0]["messages"][-2]["content"] == "[]"


@pytest.mark.parametrize("key", ["R8", "R9"])
def test_third_call_to_one_tool_is_rejected(key):
    fixture = _fixture()
    fixture["reads"][1]["name"] = "get_first_bin"
    result = _generate(
        fixture, [_call("get_first_bin", "Q7"), _call("get_first_bin", "R8"), _call("get_first_bin", key)]
    )
    assert [attempt["status"] for attempt in result["attempts"]] == ["extra_tool_call", "extra_tool_call"]


def test_guessed_retry_is_rejected():
    result = _generate(
        _fixture(), [_call("get_first_bin", "Q7"), _call("get_other_bin", "R8"), _call("get_other_bin", "R9")]
    )
    assert result["attempts"][0]["status"] == "extra_tool_call"


def test_recovery_answer_requires_known_value_and_rejects_invented_values():
    fixture = _fixture()
    with pytest.raises(Rejected, match="missing_uncertainty"):
        verify_answer({"content": "Both bins have 120."}, fixture)
    with pytest.raises(Rejected, match="unverified_recovery_claim"):
        verify_answer({"content": "Bin Q7 has 120. I did not verify bin R8, which has 80."}, fixture)


def test_prose_requires_all_values_and_full_numeric_boundaries():
    fixture = {"answer": {"first": 1025, "second": "North Pier"}}
    assert verify_answer({"content": "North Pier holds 1,025 units."}, fixture)
    with pytest.raises(Rejected, match="missing_answer_value"):
        verify_answer({"content": "North Pier holds 11025 units."}, fixture)
    with pytest.raises(Rejected, match="expected_prose"):
        verify_answer({"content": '{"first": 1025, "second": "North Pier"}'}, fixture)


def test_reused_prefix_serializes_openai_tool_arguments():
    fixture = _fixture()
    fixture.pop("recovery")
    fixture["stage"] = "C"
    fixture["reads"] = fixture["reads"][:1]
    fixture["prefix"] = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "000000001",
                    "type": "function",
                    "function": {"name": "get_first_bin", "arguments": {"bin": "Q7"}},
                }
            ],
        },
        {"role": "tool", "name": "get_first_bin", "tool_call_id": "000000001", "content": '{"quantity": 120}'},
    ]

    def reply(messages, *_):
        assert messages[-2]["tool_calls"][0]["function"]["arguments"] == '{"bin": "Q7"}'
        return _answer("Bin Q7 has a quantity of 120.")

    result = generate(fixture, float("inf"), reply=reply)
    assert result["attempts"][0]["messages"][:-1] == [*fixture["messages"], *fixture["prefix"]]


def test_prose_with_a_repeated_value_reports_it_for_both_items():
    fixture = {"answer": {"first": "Open", "second": "Open"}}
    assert verify_answer({"content": "The east branch is open, and the west branch is open."}, fixture)
    with pytest.raises(Rejected, match="missing_answer_value"):
        verify_answer({"content": "The east branch is open."}, fixture)


def test_recorded_prose_accepts_an_exact_calendar_date():
    fixture = _fixture()
    fixture.pop("recovery")
    fixture["stage"] = "B"
    fixture["reads"] = fixture["reads"][:1]
    fixture["answer"] = {"date": "2030-05-07"}
    calls = [_call("get_first_bin", "Q7"), _answer("The date is May 7, 2030.")]
    assert replay_recorded_choices(fixture, calls)[-1]["content"] == "The date is May 7, 2030."
    with pytest.raises(Rejected, match="missing_answer_value"):
        replay_recorded_choices(fixture, [calls[0], _answer("The date is May 17, 2030.")])
    with pytest.raises(Rejected, match="unexpected_arguments"):
        replay_recorded_choices(fixture, [_call("get_first_bin", "R8"), calls[1]])
