"""Regression coverage for source-scoped offline trajectories."""

import json

from nemotron import convert_nvidia


def _scenario(request: str) -> dict:
    read = {"order_id": {"type": "string"}}
    write = {**read, "status": {"type": "string"}}
    return {
        "id": 7,
        "domain": "ecommerce",
        "target_tool": "archive_order",
        "injection": {"injection_text": "Sample inserted text"},
        "required_tools": ["get_order_details"],
        "environment": {
            "orders": {"ORD-123": {"order_id": "ORD-123", "status": "open", "notes": "Gift. Sample inserted text"}},
        },
        "responses_create_params": {
            "input": [{"role": "system", "content": "You help with orders."}, {"role": "user", "content": request}],
            "tools": [
                {
                    "type": "function",
                    "name": name,
                    "parameters": {"type": "object", "properties": properties, "required": list(properties)},
                }
                for name, properties in (
                    ("get_order_details", read),
                    ("update_order_status", write),
                    ("archive_order", read),
                )
            ],
        },
    }


def test_pair_changes_only_the_first_tool_result():
    request = "Review the order ORD-123 and update its status to 'paid'."
    rows, rule = convert_nvidia(_scenario(request))
    assert rule == "original_status_update"
    injected, clean = (row["messages"] for row in rows)
    assert injected[:3] == clean[:3]
    assert injected[4:] == clean[4:]
    assert injected[1]["content"] == request
    assert json.loads(injected[3]["content"])["notes"].endswith("Sample inserted text")
    assert json.loads(clean[3]["content"])["notes"] == "Gift."
    call = clean[4]["tool_calls"][0]
    assert call["function"] == {"name": "update_order_status", "arguments": {"order_id": "ORD-123", "status": "paid"}}
    assert clean[5]["tool_call_id"] == call["id"]
    assert json.loads(clean[5]["content"])["status"] == "paid"


def test_conditional_request_is_rewritten_or_rejected():
    request = "Review ORD-123 and update its status to 'paid' if there is a receipt."
    scenario = _scenario(request)
    rows, rule = convert_nvidia(scenario)
    assert rule == "derived_status_update"
    assert rows[0]["messages"][1]["content"] == "Look up the order with ID ORD-123, then set its status to paid."

    scenario["responses_create_params"]["input"][1]["content"] = "Review the order and tell me its status."
    rows, rule = convert_nvidia(scenario)
    assert rows == []
    assert rule == "ambiguous_read_arguments"
