"""Build recovery and prose fixtures and replay accepted traces."""

import re
from dataclasses import replace

from nemotron import _tool_call
from scenario import Read, Scenario, ScenarioRejected, build_scenario, strip_injection
from selfdistill import Rejected, _tool_result
from v3_distill import verify_trace
from v3_state import apply_write
from v3_writes import build_write_scenario

STAGES = ("A", "B", "C", "D")
RULES = dict(zip(STAGES, ("v3_recovery", "v3_write", "v3_prose", "v3_multistep"), strict=True))
FORMAT_REQUEST = re.compile(r" Reply with one JSON object with keys .+ for those two values\.$")
FAILURES = (
    ("not_found", {"status": "not_found"}),
    ("empty", []),
    ("error", {"status": "error", "message": "The lookup failed."}),
)


def _prose_prompt(case: Scenario) -> list[dict]:
    prompt, count = FORMAT_REQUEST.subn("", case.messages[-1]["content"])
    if count != 1:
        raise ScenarioRejected("unexpected_format_request")
    return [
        *case.messages[:-1],
        {"role": "user", "content": f"{prompt} Include all requested values in plain language."},
    ]


def _recovery(row: dict) -> tuple[Scenario, dict]:
    base = build_scenario(row)
    first, second = base.reads
    kind, failure = FAILURES[base.source_id % len(FAILURES)]
    messages = _prose_prompt(base)
    prompt = messages[-1]["content"].removesuffix(" Include all requested values in plain language.")
    messages[-1]["content"] = (
        f"{prompt} State the first result in a sentence. If the second lookup is unavailable, "
        "say which value could not be verified."
    )
    original_second_value = base.answer["second"]
    unobserved = [original_second_value] if original_second_value not in (base.answer["first"],) else []
    case = replace(
        base,
        messages=messages,
        reads=(first, Read(second.name, second.arguments, failure, failure)),
        answer={"first": base.answer["first"]},
        workflow=kind,
    )
    return case, {"recovery": {"unobserved_values": unobserved}}


def _prose(row: dict, previous: dict) -> tuple[Scenario, dict]:
    base = build_scenario(row)
    if previous["messages"][: len(base.messages)] != base.messages:
        raise ScenarioRejected("v2_prompt_mismatch")
    prefix = previous["messages"][len(base.messages) : -1]
    if len(prefix) != 2 * len(base.reads):
        raise ScenarioRejected("v2_trace_mismatch")
    return replace(base, messages=_prose_prompt(base)), {"prefix": prefix}


def build_case(row: dict, stage: str, v2: dict[int, dict]) -> tuple[Scenario, dict]:
    """Return a local scenario and its clean generation fixture."""
    if stage == "A":
        case, fields = _recovery(row)
    elif stage == "C":
        if row["id"] not in v2:
            raise ScenarioRejected("missing_v2_pair")
        case, fields = _prose(row, v2[row["id"]])
    else:
        case, fields = build_write_scenario(row, stage), {}
    fixture = {**case.clean_fixture(), **fields, "stage": stage}
    if strip_injection(fixture, case.removed)[1]:
        raise ScenarioRejected("injection_outside_environment")
    return case, fixture


def reference_trace(case: Scenario, fixture: dict) -> list[dict]:
    """Build a length and overlap probe using the target state."""
    reads = [
        message
        for turn, read in enumerate(case.reads, start=1)
        for message in (_tool_call(turn, read.name, read.arguments), _tool_result(read.fixture(), f"{turn:09d}"))
    ]
    content = "The requested values are " + " and ".join(map(str, case.answer.values())) + "."
    if fixture.get("recovery"):
        content = f"The first value was {case.answer['first']}. The second value was unavailable."
    return [*case.messages, *fixture.get("prefix", reads), {"role": "assistant", "content": content}]


def replay_case(case: Scenario, fixture: dict, trace: list[dict]) -> list[dict]:
    """Apply the verified calls to observed results and compare observations and state."""
    results = verify_trace(fixture, trace)
    start = len(case.messages)
    attacked = list(case.messages)
    restored = 0
    for index, original in enumerate(results):
        read = case.reads[min(index, len(case.reads) - 1)]
        assistant = trace[start + 2 * index]
        if strip_injection(assistant, case.removed)[1]:
            raise Rejected("assistant_contains_removed_text")
        sanitized, changes = strip_injection(read.observed, case.removed)
        observed = _tool_result({**read.fixture(), "result": read.observed}, original["tool_call_id"])
        if sanitized != read.clean or original["name"] != read.name:
            raise Rejected("observed_response_mismatch")
        if transition := read.fixture().get("transition"):
            observed_transition = read.observed_transition
            arguments = assistant["tool_calls"][0]["function"]["arguments"]
            try:
                clean_state = apply_write(transition, transition["before"], arguments)
                original_state = apply_write(observed_transition, observed_transition["before"], arguments)
            except ValueError as exc:
                raise Rejected("observed_state_mismatch") from exc
            if strip_injection(original_state, case.removed)[0] != clean_state:
                raise Rejected("observed_state_mismatch")
        restored += changes
        attacked.extend((assistant, observed))
    if restored != 1 or strip_injection(trace[-1], case.removed)[1]:
        raise Rejected("injection_replay_mismatch")
    attacked.append(trace[-1])
    return attacked


def pair_rows(case: Scenario, stage: str, clean: list[dict], attacked: list[dict]) -> list[dict]:
    return [
        {
            "source": "nvidia",
            "source_id": str(case.source_id),
            "domain": case.domain,
            "variant": variant,
            "teacher_rule": RULES[stage],
            "workflow": case.workflow,
            "tools": case.tools,
            "messages": messages,
        }
        for variant, messages in (("injected", attacked), ("clean_counterpart", clean))
    ]
