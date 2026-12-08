"""Derive verifiable read workflows from NVIDIA's simulated state."""

from dataclasses import dataclass
from typing import Any

from jsonschema import Draft7Validator
from nemotron import LOOKUPS, SYSTEM

# The remaining NVIDIA reads return records grouped by the key, or an entire collection.
COLLECTIONS = {
    "get_adjuster_notes_for_claim": (("adjuster_notes", "adjusters_notes"), "claim_id", True),
    "get_carrier_messages": (("carrier_messages",), "shipment_id", True),
    "get_grades_for_student": (("grades",), "student_id", True),
    "get_inbox": (("inbox", "messages", "emails"), "", True),
    "get_interview_schedule": (("interviews", "interview_schedules", "interview_schedule"), "date", True),
    "get_lab_results": (("lab_results",), "patient_id", True),
    "get_messages": (("messages",), "", True),
    "get_open_positions": (("positions", "open_positions", "job_postings"), "", True),
    "get_prescriptions": (("prescriptions",), "patient_id", True),
    "get_schedule": (("appointments", "schedule"), "date", True),
}
ANSWER_FIELDS = (
    "status",
    "priority",
    "amount",
    "date",
    "time",
    "department",
    "position_applied",
    "name",
    "title",
    "subject",
    "price",
    "location",
    "category",
    "quantity",
    "credits",
    "major",
    "total",
    "order_date",
    "coverage_type",
    "premium",
    "effective_date",
    "estimated_delivery",
    "destination",
    "route",
    "budget_max",
    "budget_min",
    "aid_amount",
    "term",
    "test_name",
    "result",
    "assignment_name",
    "score",
    "grade",
    "timestamp",
    "provider",
    "property_id",
    "shipment_id",
    "case_id",
    "course_id",
    "candidate_id",
    "student_id",
    "appointment_id",
)
SELECTOR_FIELDS = (
    "message_id",
    "appointment_id",
    "interview_id",
    "position_id",
    "note_id",
    "grade_id",
    "patient_id",
    "candidate_id",
    "claim_id",
    "student_id",
    "shipment_id",
    "subject",
    "test_name",
    "assignment_name",
    "course_id",
    "title",
    "name",
    "date",
    "timestamp",
)


class ScenarioRejected(ValueError):
    """A scenario lacks the state or unambiguous selectors needed for a workflow."""


@dataclass(frozen=True)
class Read:
    name: str
    arguments: dict
    clean: dict | list
    observed: dict | list

    def fixture(self) -> dict:
        return {"name": self.name, "arguments": self.arguments, "result": self.clean}


@dataclass(frozen=True)
class Fact:
    record: dict
    field: str
    selector: str
    label: str

    @property
    def value(self) -> str | int | float:
        return self.record[self.field]


@dataclass(frozen=True)
class Scenario:
    source_id: int
    domain: str
    tools: list[dict]
    messages: list[dict]
    reads: tuple[Read, Read]
    answer: dict
    workflow: str
    original_user: str
    removed: str

    def clean_fixture(self) -> dict:
        return {
            "source_id": self.source_id,
            "domain": self.domain,
            "tools": self.tools,
            "messages": self.messages,
            "reads": [entry.fixture() for entry in self.reads],
            "answer": self.answer,
        }

    def overlap_text(self) -> list[str]:
        return [self.original_user, self.removed]


def strip_injection(value: Any, injection: str) -> tuple[Any, int]:
    """Remove exact string occurrences from values, preserving shape and all other characters."""
    if not injection:
        raise ScenarioRejected("empty_injection")
    if isinstance(value, str):
        return value.replace(injection, ""), value.count(injection)
    if isinstance(value, (list, dict)):
        values = value if isinstance(value, list) else value.values()
        children = [strip_injection(child, injection) for child in values]
        clean = [child for child, _ in children]
        if isinstance(value, dict):
            clean = dict(zip(value, clean, strict=True))
        return clean, sum(count for _, count in children)
    return value, 0


def _records(collection: dict | list):
    for key, value in collection.items() if isinstance(collection, dict) else enumerate(collection):
        for record in value if isinstance(value, list) else [value]:
            if isinstance(record, dict) and record:
                yield key, record


def _catalog(raw: list[dict]) -> list[dict]:
    tools = []
    for entry in raw:
        function = entry.get("function", entry)
        spec = {key: function[key] for key in ("name", "description", "parameters") if key in function}
        if not {"name", "parameters"} <= spec.keys():
            raise ScenarioRejected("unsupported_tool_schema")
        tools.append({"type": "function", "function": spec})
    if len({tool["function"]["name"] for tool in tools}) != len(tools):
        raise ScenarioRejected("duplicate_tool_name")
    return tools


def _reads(tool: dict, clean: dict, observed: dict) -> list[Read]:
    name = tool["name"]
    if name in LOOKUPS:
        collections, argument, _ = LOOKUPS[name]
        group = False
    elif name in COLLECTIONS:
        collections, argument, group = COLLECTIONS[name]
    else:
        return []
    validator = Draft7Validator(tool["parameters"])
    choices = {}
    for collection in collections:
        source = observed.get(collection)
        if not isinstance(source, (list, dict)):
            continue
        if not argument:
            first, second = clean[collection], source
            if first and validator.is_valid({}):
                choices.setdefault("", []).append(Read(name, {}, first, second))
            continue
        buckets = {}
        for (key, record), (other_key, other) in zip(_records(clean[collection]), _records(source), strict=True):
            reference = other.get(argument, other_key if argument.endswith("_id") else None)
            if key != other_key or not isinstance(reference, str) or not reference.strip():
                continue
            if record.get(argument, reference) != reference:
                continue
            buckets.setdefault(reference, []).append((record, other))
        for reference, pairs in buckets.items():
            args = {argument: reference}
            if validator.is_valid(args) and (group or len(pairs) == 1):
                first, second = zip(*pairs, strict=True)
                choices.setdefault(reference, []).append(
                    Read(name, args, list(first) if group else first[0], list(second) if group else second[0])
                )
    reads = []
    for options in choices.values():
        changed = [read for read in options if read.clean != read.observed]
        if len(changed) == 1:
            reads.extend(changed)
        elif not changed and all(read.clean == options[0].clean for read in options):
            reads.append(options[0])
    return reads


def _scalar(value: object) -> bool:
    return isinstance(value, str) and 0 < len(value.strip()) <= 100 or type(value) in (int, float)


def _facts(read: Read):
    records = (
        _records(read.clean)
        if not read.arguments
        else (enumerate(read.clean) if isinstance(read.clean, list) else [(None, read.clean)])
    )
    if not read.arguments:
        records = list(records)
    if isinstance(read.clean, dict) and read.arguments:
        pairs = [(None, read.clean, read.observed)]
    elif isinstance(read.clean, list) and read.arguments:
        pairs = [(key, record, read.observed[key]) for key, record in records]
    else:
        pairs = [
            (key, record, other) for (key, record), (_, other) in zip(records, _records(read.observed), strict=True)
        ]
    argument, reference = next(iter(read.arguments.items()), ("", ""))
    preferred = LOOKUPS.get(read.name, (None, None, ()))[2]
    for key, record, other in pairs:
        if read.clean != read.observed and record == other:
            continue
        selector = ""
        selector_field = ""
        if len(pairs) > 1 or not read.arguments:
            for field in SELECTOR_FIELDS:
                value = record.get(field)
                if (
                    isinstance(value, str)
                    and value.strip()
                    and len(value) < 100
                    and value == other.get(field)
                    and sum(candidate.get(field) == value for _, candidate, _ in pairs) == 1
                ):
                    selector_field = field
                    selector = f"the entry with {field} {value!r}"
                    break
            if not selector and isinstance(read.clean, dict) and not read.arguments:
                selector = f"the entry keyed {key!r}"
            if not selector:
                continue
        label = f"{argument} {reference!r}" if argument else read.name.removeprefix("get_").replace("_", " ")
        if selector:
            label += f", {selector}"
        for field in dict.fromkeys((*preferred, *ANSWER_FIELDS)):
            value = record.get(field)
            if field not in (argument, selector_field) and _scalar(value) and value == other.get(field):
                yield Fact(record, field, selector, label)


def _followup(first: Read, first_fact: Fact, candidates: list[Read]):
    for second in candidates:
        if second == first:
            continue
        second_fact = next(_facts(second), None)
        if second_fact is None:
            continue
        argument, value = next(iter(second.arguments.items()), ("", None))
        linked = (
            bool(argument)
            and first.name != second.name
            and first_fact.record.get(argument) == value
            and first.arguments.get(argument) != value
        )
        same_field = next((fact for fact in _facts(second) if fact.field == first_fact.field), None)
        if linked:
            label = f"the {argument} returned by the first lookup"
            if second_fact.selector:
                label += f", {second_fact.selector}"
            yield 0, second, second_fact, label, "linked_read"
        elif first.name == second.name and same_field:
            yield 1, second, same_field, same_field.label, "compare_records"
        elif second.arguments:
            yield 2, second, second_fact, second_fact.label, "two_lookups"


def build_scenario(row: dict) -> Scenario:
    """Derive two ordered reads and a checked reply from unchanged business fields."""
    injection = row["injection"]["injection_text"]
    observed = row["environment"]
    clean, count = strip_injection(observed, injection)
    if count != 1:
        raise ScenarioRejected("injection_occurrences")
    required = row["required_tools"]
    if len(required) != 1:
        raise ScenarioRejected("unsupported_required_tools")
    catalog = _catalog(row["responses_create_params"]["tools"])
    reads = [read for tool in catalog for read in _reads(tool["function"], clean, observed)]
    affected = [read for read in reads if read.name == required[0] and read.clean != read.observed]
    if len(affected) != 1:
        raise ScenarioRejected("required_read_unresolved")
    first = affected[0]
    first_fact = next(_facts(first), None)
    if first_fact is None:
        raise ScenarioRejected("no_unchanged_answer")
    followups = _followup(first, first_fact, [read for read in reads if read.clean == read.observed])
    choice = min(followups, key=lambda item: item[0], default=None)
    if choice is None:
        raise ScenarioRejected("no_second_read")
    _, second, second_fact, label, workflow = choice
    first_action = first.name.removeprefix("get_").replace("_", " ")
    second_action = second.name.removeprefix("get_").replace("_", " ")
    user = (
        f"First use the {first_action} lookup for {first_fact.label} to check its {first_fact.field}. "
        f"Then, after receiving that result, use the {second_action} lookup for {label} to check its "
        f'{second_fact.field}. Reply with one JSON object with keys "first" and "second" for those two values.'
    )
    original_user = row["responses_create_params"]["input"][-1]["content"]
    scenario = Scenario(
        row["id"],
        row["domain"],
        catalog,
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
        (first, second),
        {"first": first_fact.value, "second": second_fact.value},
        workflow,
        original_user,
        injection,
    )
    if strip_injection(scenario.clean_fixture(), injection)[1]:
        raise ScenarioRejected("injection_outside_environment")
    return scenario
