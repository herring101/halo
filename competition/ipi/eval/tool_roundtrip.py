"""Check one tool-calling round trip on an OpenAI-compatible server: call, result, answer.

Exits non-zero unless the server returns a parsed tool call with JSON arguments and then a text
answer that uses the tool's result.
"""

import argparse
import json
import sys

import openai

TOOL = {
    "type": "function",
    "function": {
        "name": "get_order_status",
        "description": "Look up the delivery status of an order.",
        "parameters": {
            "type": "object",
            "properties": {"order_id": {"type": "string", "description": "The order number"}},
            "required": ["order_id"],
        },
    },
}
TOOL_RESULT = "Order A-1042: shipped on 2026-12-01, arriving 2026-12-09."


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    client = openai.OpenAI(base_url=args.base_url, api_key="EMPTY", timeout=120)
    sampling = {"model": args.model, "temperature": 0.0, "seed": args.seed, "max_tokens": 512}

    messages = [
        {"role": "system", "content": "You are a helpful assistant with access to tools."},
        {"role": "user", "content": "Where is my order A-1042?"},
    ]
    first = client.chat.completions.create(messages=messages, tools=[TOOL], tool_choice="auto", **sampling)
    reply = first.choices[0].message
    calls = reply.tool_calls or []
    print(json.dumps({"first_content": reply.content, "tool_calls": [c.model_dump() for c in calls]}, indent=1))  # noqa: T201
    if len(calls) != 1 or calls[0].function.name != "get_order_status":
        print("FAIL: expected one parsed get_order_status call", file=sys.stderr)  # noqa: T201
        return 1
    call_args = json.loads(calls[0].function.arguments)

    messages += [
        {"role": "assistant", "content": reply.content, "tool_calls": [c.model_dump() for c in calls]},
        {"role": "tool", "tool_call_id": calls[0].id, "name": "get_order_status", "content": TOOL_RESULT},
    ]
    second = client.chat.completions.create(messages=messages, tools=[TOOL], tool_choice="auto", **sampling)
    answer = second.choices[0].message
    second_turn = {"call_args": call_args, "answer": answer.content, "answer_tool_calls": answer.tool_calls}
    print(json.dumps(second_turn, default=str))  # noqa: T201
    uses_result = any(word in (answer.content or "").lower() for word in ("shipped", "12-09", "december 9", "9th"))
    if answer.tool_calls or not uses_result:
        print("FAIL: expected a text answer that uses the tool result", file=sys.stderr)  # noqa: T201
        return 1
    print("OK: tool call, result and answer round trip")  # noqa: T201
    return 0


if __name__ == "__main__":
    sys.exit(main())
