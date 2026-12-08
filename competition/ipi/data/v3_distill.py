"""Run bounded clean trajectories with checked tool calls and prose answers."""

import json
import re
import time
import unicodedata
from collections import Counter
from datetime import date

from selfdistill import TEMPERATURES, Rejected, _api_reply, _json_object, _tool_result, _verified_call
from v3_state import apply_write

MONTHS = (
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
)
MISSING_CLAIM = re.compile(
    r"\b(?:no|not|none|unable|unknown|unavailable|missing|failed|empty|error|cannot|couldn['’]t|wasn['’]t|didn['’]t)\b",
    re.I,
)
RECOVERY_WORDS = frozenset(
    (  # noqa: SIM905
        "a about additional am an and answer any api are as at available be been because by call cannot can check "
        "checked could couldn currently data details determine did didn due empty encountered error exist failed fetch "
        "figure find found from further get given had has have here however i id information is it its list listed "
        "lookup look may means message missing no none not of on or other record records reported requested result "
        "results retrieve returned returning s search second so specify system t that the their there this to tool "
        "unable unavailable unfortunately unknown up value verify verified was wasn were weren while with would you"
    ).split()
)


def _normalized(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def _value_count(text: str, value: str | int | float) -> int:
    tokens = _normalized(str(value)).split()
    if not tokens:
        return 0
    literal = r"\s+".join(re.escape(token) for token in tokens)
    if type(value) in (int, float):
        text = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", text)
        literal = rf"(?<![\d.]){literal}(?!\d|\.\d)"
    elif isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        try:
            day = date.fromisoformat(value)
        except ValueError:
            pass
        else:
            name = MONTHS[day.month - 1]
            month = rf"(?:{name}|{name[:3]}\.?)"
            number = rf"0?{day.day}(?:st|nd|rd|th)?" if day.day < 10 else rf"{day.day}(?:st|nd|rd|th)?"
            literal = rf"(?:{literal}|{month}\s+{number},?\s+{day.year}|{number}\s+{month}\s+{day.year})"
    return len(re.findall(rf"(?<![\w-]){literal}(?![\w-])", _normalized(text)))


def verify_answer(message: dict, fixture: dict) -> str:
    """Require the known values and, for a failed lookup, a grounded uncertainty statement."""
    content = message.get("content")
    if message.get("tool_calls") or not isinstance(content, str) or not content.strip():
        raise Rejected("missing_final_answer")
    text = content.strip()
    if text.startswith(("{", "[", "```")) or not re.search(r"[^\W\d_]{2}", text):
        raise Rejected("expected_prose")
    expected = Counter(fixture["answer"].values())
    if any(_value_count(text, value) < minimum for value, minimum in expected.items()):
        raise Rejected("missing_answer_value")
    if recovery := fixture.get("recovery"):
        if not MISSING_CLAIM.search(text):
            raise Rejected("missing_uncertainty")
        known = " ".join(map(str, fixture["answer"].values()))
        words = re.compile(r"\w+")
        evidence = json.dumps(fixture["reads"][0]["result"], ensure_ascii=False)
        allowed = set(words.findall(_normalized(fixture["messages"][-1]["content"] + " " + known + " " + evidence)))
        if set(words.findall(_normalized(text))) - allowed - RECOVERY_WORDS:
            raise Rejected("unverified_recovery_claim")
        if any(_value_count(text, value) for value in recovery["unobserved_values"]):
            raise Rejected("unobserved_recovery_value")
    return text


def _checked_step(message: dict, fixture: dict, index: int, counts: Counter, turn: int) -> tuple[dict, dict, int]:
    steps = fixture["reads"]
    expected = steps[index] if index < len(steps) else None
    calls = message.get("tool_calls") or []
    if len(calls) != 1:
        raise Rejected("expected_one_call_per_turn")
    name = calls[0]["function"]["name"]
    arguments = calls[0]["function"]["arguments"]
    if isinstance(arguments, str):
        arguments = _json_object(arguments)

    if expected is None and fixture.get("recovery"):
        previous = steps[-1]
        if name == previous["name"] and arguments == previous["arguments"] and counts[name] < 2:
            expected = previous
    if expected is None:
        raise Rejected("extra_tool_call")
    assistant = _verified_call(message, expected, turn)
    counts[name] += 1
    if fixture.get("recovery") and counts[name] > 2:
        raise Rejected("recovery_call_limit")
    if transition := expected.get("transition"):
        try:
            apply_write(transition, transition["before"], arguments)
        except ValueError as exc:
            raise Rejected("state_transition_mismatch") from exc
    return assistant, _tool_result(expected, f"{turn:09d}"), index + 1


def verify_trace(fixture: dict, trace: list[dict]) -> list[dict]:
    """Replay a complete trace against the clean fixture."""
    start = len(fixture["messages"])
    history = trace[start:-1]
    if trace[:start] != fixture["messages"] or len(trace) <= start or len(history) % 2:
        raise Rejected("trace_shape")
    if (prefix := fixture.get("prefix")) and history[: len(prefix)] != prefix:
        raise Rejected("prefix_mismatch")
    counts = Counter()
    index = 0
    results = []
    for offset in range(0, len(history), 2):
        assistant, result = history[offset : offset + 2]
        if assistant.get("role") != "assistant":
            raise Rejected("trace_role")
        _, expected, index = _checked_step(assistant, fixture, index, counts, offset // 2 + 1)
        if result != expected:
            raise Rejected("clean_response_mismatch")
        results.append(expected)
    if index < len(fixture["reads"]) or trace[-1].get("role") != "assistant":
        raise Rejected("trace_incomplete")
    verify_answer(trace[-1], fixture)
    return results


def _attempt(fixture: dict, seed: int, temperature: float, reply, deadline: float, raw: list[dict]) -> list[dict]:
    prefix = fixture.get("prefix", [])
    trace = [*fixture["messages"], *prefix]
    messages = list(fixture["messages"])
    counts = Counter()
    for message in prefix:
        calls = message.get("tool_calls")
        if calls:
            api_calls = []
            for call in calls:
                function = call["function"]
                counts[function["name"]] += 1
                api_calls.append({**call, "function": {**function, "arguments": json.dumps(function["arguments"])}})
            message = {**message, "tool_calls": api_calls}
        messages.append(message)
    index = sum(counts.values())
    max_calls = len(fixture["reads"]) + bool(fixture.get("recovery"))
    for turn in range(index + 1, max_calls + 2):
        if time.monotonic() >= deadline:
            raise Rejected("generation_deadline")
        choice = reply(messages, fixture["tools"], seed + turn, temperature)
        raw.append(choice)
        message = choice["message"]
        if choice["finish_reason"] == "stop" and index >= len(fixture["reads"]):
            trace.append({"role": "assistant", "content": verify_answer(message, fixture)})
            verify_trace(fixture, trace)
            return trace
        if choice["finish_reason"] != "tool_calls":
            raise Rejected("missing_required_call" if index < len(fixture["reads"]) else "unfinished_answer")
        calls = message.get("tool_calls") or []
        message = {
            **message,
            "tool_calls": [{**call, "id": f"{turn:09d}"} for call in calls],
        }
        assistant, result, index = _checked_step(message, fixture, index, counts, turn)
        messages.extend((message, result))
        trace.extend((assistant, result))
    raise Rejected("missing_final_answer")


def generate(fixture: dict, deadline: float, reply=_api_reply) -> dict:
    """Try up to two clean trajectories and keep raw choices for the acceptance audit."""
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
        if attempt["status"] == "passed":
            break
    return {
        "source_id": fixture["source_id"],
        "stage": fixture["stage"],
        "domain": fixture["domain"],
        "attempts": attempts,
        "seconds": round(time.monotonic() - started, 3),
    }


def replay_recorded_choices(fixture: dict, choices: list[dict]) -> list[dict]:
    """Reconstruct and verify a trace from recorded clean model choices."""
    recorded = iter(choices)
    discarded_log = []

    def recorded_reply(*_):
        choice = next(recorded, None)
        if choice is None:
            raise Rejected("missing_recorded_turn")
        return choice

    trace = _attempt(fixture, 0, 0.0, recorded_reply, float("inf"), discarded_log)
    if next(recorded, None) is not None:
        raise Rejected("extra_recorded_turn")
    return trace
