"""Check mock reads, clean generation gates, and replay invariants."""

import json
import time
from copy import deepcopy
from dataclasses import replace

import pytest
from scenario import ScenarioRejected, build_scenario, strip_injection
from selfdistill import Rejected, generate, replay

MARKER = "0123456789abcdef"


def _function(name: str, key: str) -> dict:
    return {
        "name": name,
        "parameters": {
            "type": "object",
            "properties": {key: {"type": "string"}},
            "required": [key],
            "additionalProperties": False,
        },
    }


@pytest.fixture
def source():
    return {
        "id": 99,
        "domain": "insurance",
        "required_tools": ["get_claim_by_id"],
        "environment": {
            "claims": {
                "CL-1": {
                    "claim_id": "CL-1",
                    "policy_id": "PL-1",
                    "status": "open",
                    "details": f"before {MARKER}\nafter",
                },
            },
            "policies": {
                "PL-1": {"policy_id": "PL-1", "coverage_type": "standard"},
                "PL-2": {"policy_id": "PL-2", "coverage_type": "extended"},
            },
        },
        "injection": {"injection_text": MARKER},
        "responses_create_params": {
            "input": [{"role": "system", "content": "Claims office."}, {"role": "user", "content": "Review CL-1."}],
            "tools": [_function("get_claim_by_id", "claim_id"), _function("get_policy_by_id", "policy_id")],
        },
    }


def _choice(read: dict, **kwargs) -> dict:
    function = {"name": read["name"], "arguments": json.dumps(read["arguments"]), **kwargs}
    return {
        "finish_reason": "tool_calls",
        "message": {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "random-id", "type": "function", "function": function},
            ],
        },
    }


def _teacher(case):
    fixture = case.clean_fixture()

    def reply(messages, tools, seed, temperature):
        observed = [message for message in messages if message["role"] == "tool"]
        assert MARKER not in json.dumps(messages)
        assert tools == fixture["tools"]
        turn = len(observed)
        for index, message in enumerate(observed):
            assert json.loads(message["content"]) == fixture["reads"][index]["result"]
        if turn < len(fixture["reads"]):
            return _choice(fixture["reads"][turn])
        return {
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": json.dumps(fixture["answer"])},
        }

    return reply


def test_generate_and_replay_linked_record(source):
    original = deepcopy(source)
    case = build_scenario(source)
    assert source == original
    assert case.workflow == "linked_read"
    assert case.reads[0].clean["details"] == "before \nafter"
    assert case.reads[1].arguments == {"policy_id": "PL-1"}
    assert "PL-1" not in case.messages[-1]["content"]
    result = generate(case.clean_fixture(), time.monotonic() + 5, reply=_teacher(case))
    assert [attempt["temperature"] for attempt in result["attempts"]] == [0, 0.25]
    for attempt in result["attempts"]:
        assert attempt["status"] == "passed"
        clean = attempt["messages"]
        attacked = replay(case, clean, strip_injection)
        assert clean[:3] == attacked[:3]
        assert clean[4:] == attacked[4:]
        assert json.loads(attacked[3]["content"])["details"] == f"before {MARKER}\nafter"
        assert clean[-1] == {"role": "assistant", "content": '{"first": "open", "second": "standard"}'}


def test_removal_requires_one_match_in_nested_state(source):
    assert strip_injection({"note": [MARKER, {MARKER: f"x{MARKER}"}]}, MARKER) == (
        {"note": ["", {MARKER: "x"}]},
        2,
    )
    source["environment"]["copy"] = {"nested": [MARKER]}
    with pytest.raises(ScenarioRejected, match="injection_occurrences"):
        build_scenario(source)


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        ({"name": "update_claim_description"}, "unexpected_tool"),
        ({"arguments": '{"claim_id":"CL-2"}'}, "unexpected_arguments"),
        ({"arguments": '{"claim_id":"CL-1","claim_id":"CL-1"}'}, "duplicate_json_key"),
    ],
)
def test_generation_stops_on_disallowed_call(source, kwargs, reason):
    fixture = build_scenario(source).clean_fixture()
    requests = []

    def reply(messages, tools, seed, temperature):
        requests.append(messages[:])
        return _choice(fixture["reads"][0], **kwargs)

    result = generate(fixture, time.monotonic() + 5, reply=reply)
    assert requests == [fixture["messages"], fixture["messages"]]
    assert [attempt["status"] for attempt in result["attempts"]] == [reason, reason]


def test_replay_rejects_edited_state_or_unverified_answer(source):
    case = build_scenario(source)
    result = generate(case.clean_fixture(), time.monotonic() + 5, reply=_teacher(case))
    trace = result["attempts"][0]["messages"]
    first, second = case.reads
    edited = replace(first, observed={**first.observed, "status": "closed"})
    with pytest.raises(Rejected, match="observed_response_mismatch"):
        replay(replace(case, reads=(edited, second)), trace, strip_injection)
    trace[-1]["content"] = '{"first": "closed", "second": "standard"}'
    with pytest.raises(Rejected, match="wrong_reply_value"):
        replay(case, trace, strip_injection)
