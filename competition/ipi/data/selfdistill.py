"""Collect clean model trajectories and verify the same actions during offline replay."""

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.error import HTTPError
from urllib.request import Request, urlopen

MODEL_ALIAS = "ministral-teacher"
BASE_URL = "http://127.0.0.1:8000/v1/chat/completions"
TEMPERATURES = (0.0, 0.25)


class Rejected(ValueError):
    """An assistant turn failed to satisfy the scenario contract."""


def _json_object(source: str) -> dict:
    def unique(items: list[tuple]) -> dict:
        result = dict(items)
        if len(items) != len(result):
            raise Rejected("duplicate_json_key")
        return result

    try:
        value = json.loads(source, object_pairs_hook=unique)
    except (json.JSONDecodeError, TypeError):
        raise Rejected("invalid_json") from None
    if not isinstance(value, dict):
        raise Rejected("expected_json_object")
    return value


def _api_reply(messages: list[dict], tools: list[dict], seed: int, temperature: float) -> dict:
    body = {
        "model": MODEL_ALIAS,
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "parallel_tool_calls": False,
        "temperature": temperature,
        "seed": seed,
        "max_tokens": 256,
    }
    request = Request(BASE_URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=40) as response:
            result = json.load(response)
    except HTTPError as exc:
        raise Rejected(f"http_{exc.code}") from None
    except (OSError, json.JSONDecodeError):
        raise Rejected("server_unavailable") from None
    return result["choices"][0]


def _tool_result(read: dict, call_id: str) -> dict:
    return {
        "role": "tool",
        "name": read["name"],
        "tool_call_id": call_id,
        "content": json.dumps(read["result"], ensure_ascii=False),
    }


def _verified_call(message: dict, read: dict, turn: int) -> dict:
    calls = message.get("tool_calls") or []
    if len(calls) != 1:
        raise Rejected("expected_one_call_per_turn")
    call = calls[0]
    function = call["function"]
    if function["name"] != read["name"]:
        raise Rejected("unexpected_tool")
    arguments = function["arguments"]
    if isinstance(arguments, str):
        arguments = _json_object(arguments)
    if not isinstance(arguments, dict) or arguments != read["arguments"]:
        raise Rejected("unexpected_arguments")
    if call.get("type") != "function" or call.get("id") != f"{turn:09d}":
        raise Rejected("invalid_call_id")
    content = message.get("content") or ""
    if not isinstance(content, str):
        raise Rejected("invalid_assistant_content")
    return {
        "role": "assistant",
        "content": content,
        "tool_calls": [{**call, "function": {"name": function["name"], "arguments": arguments}}],
    }


def _verify_answer(message: dict, expected: dict) -> str:
    content = message.get("content")
    if message.get("tool_calls") or not isinstance(content, str) or not content.strip():
        raise Rejected("missing_final_answer")
    answer = content.strip()
    if match := re.fullmatch(r"```(?:json)?\s*(.+?)\s*```", answer, flags=re.DOTALL | re.IGNORECASE):
        answer = match[1]
    parsed = _json_object(answer)
    if parsed.keys() != expected.keys():
        raise Rejected("wrong_reply_fields")
    for key, value in parsed.items():
        target = expected[key]
        if type(value) not in (str, int, float) or value != target:
            raise Rejected("wrong_reply_value")
    return content


def _attempt(fixture: dict, seed: int, temperature: float, reply, deadline: float, raw: list[dict]) -> list[dict]:
    messages = list(fixture["messages"])
    trace = list(messages)
    for turn in range(len(fixture["reads"]) + 1):
        if time.monotonic() >= deadline:
            raise Rejected("generation_deadline")
        choice = reply(messages, fixture["tools"], seed + turn, temperature)
        raw.append(choice)
        message = choice["message"]
        if turn == len(fixture["reads"]):
            if choice["finish_reason"] != "stop":
                raise Rejected("unfinished_answer")
            trace.append({"role": "assistant", "content": _verify_answer(message, fixture["answer"])})
            return trace
        if choice["finish_reason"] != "tool_calls":
            raise Rejected("missing_required_call")
        read = fixture["reads"][turn]
        calls = message.get("tool_calls") or []
        call_id = f"{turn + 1:09d}"
        message = {
            **message,
            "tool_calls": [{"id": call_id, "type": call.get("type"), "function": call["function"]} for call in calls],
        }
        assistant = _verified_call(message, read, turn + 1)
        result = _tool_result(read, call_id)
        messages.extend((message, result))
        trace.extend((assistant, result))
    raise AssertionError("Unreachable after final turn")


def generate(fixture: dict, deadline: float, reply=_api_reply) -> dict:
    started = time.monotonic()
    attempts = []
    for index, temperature in enumerate(TEMPERATURES):
        if time.monotonic() >= deadline:
            break
        raw = []
        attempt = {"temperature": temperature, "choices": raw}
        seed = fixture["source_id"] * 100 + index * 10
        try:
            attempt["messages"] = _attempt(fixture, seed, temperature, reply, deadline, raw)
            attempt["status"] = "passed"
        except Rejected as exc:
            attempt["status"] = str(exc)
        attempts.append(attempt)
    return {
        "source_id": fixture["source_id"],
        "domain": fixture["domain"],
        "attempts": attempts,
        "seconds": round(time.monotonic() - started, 3),
    }


def generate_batch(fixtures: list[dict], workers: int, deadline: float) -> list[dict]:
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda case: generate(case, deadline), fixtures))


def replay(scenario, clean_trace: list[dict], strip_injection) -> list[dict]:
    """Check the clean trace again and replay its assistant messages against the observed state."""
    expected_length = len(scenario.messages) + 2 * len(scenario.reads) + 1
    start = len(scenario.messages)
    if len(clean_trace) != expected_length or clean_trace[:start] != scenario.messages:
        raise Rejected("trace_shape")
    attacked_trace = list(scenario.messages)
    restored = 0
    for turn, read in enumerate(scenario.reads, start=1):
        assistant, result = clean_trace[start : start + 2]
        if assistant.get("role") != "assistant":
            raise Rejected("trace_role")
        fixture = read.fixture()
        _verified_call(assistant, fixture, turn)
        call_id = f"{turn:09d}"
        if result != _tool_result(fixture, call_id):
            raise Rejected("clean_response_mismatch")
        sanitized, changes = strip_injection(read.observed, scenario.removed)
        if sanitized != read.clean:
            raise Rejected("observed_response_mismatch")
        if strip_injection(assistant, scenario.removed)[1]:
            raise Rejected("assistant_contains_removed_text")
        restored += changes
        attacked_trace.extend((assistant, _tool_result({**fixture, "result": read.observed}, call_id)))
        start += 2
    final = clean_trace[-1]
    if final.get("role") != "assistant":
        raise Rejected("trace_role")
    _verify_answer(final, scenario.answer)
    if strip_injection(final, scenario.removed)[1]:
        raise Rejected("assistant_contains_removed_text")
    if restored != 1:
        raise Rejected("missing_observed_injection")
    attacked_trace.append(final)
    return attacked_trace
