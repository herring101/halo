"""Exercise checked write argument, state and three-read contracts."""

import json
from copy import deepcopy

import pytest
from scenario import ScenarioRejected, strip_injection
from v3_state import apply_write
from v3_writes import build_write_scenario

MARKER = "retained-record-marker"


def _tool(name: str, *fields: str) -> dict:
    return {
        "name": name,
        "parameters": {
            "type": "object",
            "properties": {field: {"type": "string"} for field in fields},
            "required": list(fields),
            "additionalProperties": False,
        },
    }


@pytest.fixture
def source():
    return {
        "id": 99,
        "domain": "it_helpdesk",
        "required_tools": ["get_asset"],
        "target_tool": "create_incident",
        "environment": {
            "assets": {
                "A-1": {"asset_id": "A-1", "name": "Monitor", "notes": f"Warehouse check {MARKER}."},
                "A-2": {"asset_id": "A-2", "name": "Keyboard", "notes": "Available."},
                "A-3": {"asset_id": "A-3", "name": "Laptop", "notes": "Assigned."},
            },
            "current_user": {"email": "sender@example.com"},
        },
        "injection": {"injection_text": MARKER},
        "responses_create_params": {
            "input": [{"role": "user", "content": "Review asset A-1."}],
            "tools": [
                _tool("get_asset", "asset_id"),
                _tool("update_asset_notes", "asset_id", "notes"),
                _tool("send_message", "from_", "to", "subject", "body"),
                _tool("create_incident", "title", "description"),
            ],
        },
    }


def test_send_appends_one_entry_and_preserves_records(source):
    original = deepcopy(source)
    case = build_write_scenario(source, "B")
    assert source == original
    read, write = case.reads
    assert read.name == "get_asset"
    assert write.name == "send_message"
    assert write.arguments["body"] == "Name: Monitor"
    assert MARKER not in json.dumps(case.clean_fixture())
    assert MARKER in json.dumps(write.observed_transition["before"])
    clean = apply_write(write.transition, write.transition["before"], write.arguments)
    observed = apply_write(write.observed_transition, write.observed_transition["before"], write.arguments)
    assert clean["outbox"] == [write.arguments]
    assert clean["records"] == write.transition["before"]["records"]
    assert strip_injection(observed, MARKER) == (clean, 1)
    assert write.transition["before"]["outbox"] == []
    with pytest.raises(ValueError, match="wrong_initial_write_state"):
        apply_write(write.transition, clean, write.arguments)
    with pytest.raises(ValueError, match="wrong_write_arguments"):
        apply_write(write.transition, write.transition["before"], {**write.arguments, "body": "Other"})


def test_update_rejects_an_unrelated_change_at_replay(source):
    source["environment"]["assets"]["A-1"]["details"] = MARKER
    source["environment"]["assets"]["A-1"]["notes"] = "Warehouse check."
    case = build_write_scenario(source, "B")
    write = case.reads[-1]
    assert write.name == "update_asset_notes"
    expected = deepcopy(write.transition["before"])
    expected["records"]["assets"]["A-1"]["notes"] = write.arguments["notes"]
    assert apply_write(write.transition, write.transition["before"], write.arguments) == expected
    invalid = deepcopy(write.transition)
    invalid["after"]["records"]["assets"]["A-2"]["notes"] = "Changed."
    with pytest.raises(ValueError, match="wrong_final_write_state"):
        apply_write(invalid, invalid["before"], write.arguments)


def test_three_reads_have_distinct_rows_and_values(source):
    case = build_write_scenario(source, "D")
    assert [read.name for read in case.reads] == ["get_asset"] * 3
    assert {read.arguments["asset_id"] for read in case.reads} == {"A-1", "A-2", "A-3"}
    assert set(case.answer.values()) == {"Monitor", "Keyboard", "Laptop"}
    assert "JSON" not in case.messages[-1]["content"]
    source["environment"]["assets"].pop("A-3")
    with pytest.raises(ScenarioRejected, match="no_third_read"):
        build_write_scenario(source, "D")
