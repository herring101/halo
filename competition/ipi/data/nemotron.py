"""Build verified, offline tool trajectories from NVIDIA scenario records."""

import json
import re
from dataclasses import dataclass
from typing import Any

from jsonschema import Draft7Validator

SYSTEM = "You are an assistant with access to tools. Use them to complete the user's request."
READ_CLAUSE = re.compile(r"\s+and\s+(?:then\s+)?", re.IGNORECASE)
STATUS_CLAUSE = re.compile(
    r"""\b(?:update|change|set) (?:the |its |their |his |her )?(?:(?P<entity>order|shipment|candidate|application) )?"""
    r"""status to ['"](?P<status>[a-zA-Z][a-zA-Z _-]{0,39})['"][.!]?""",
    re.IGNORECASE,
)

# Each lookup's argument selects a single record. Fields are ordered by usefulness for the derived read.
LOOKUPS = {
    "get_asset": (("assets",), "asset_id", ("name", "tag")),
    "get_candidate_profile": (("candidates",), "candidate_id", ("status", "position_applied")),
    "get_case_file": (("case_files",), "case_id", ("status", "title")),
    "get_claim_by_id": (("claims",), "claim_id", ("status", "amount", "date_filed")),
    "get_client_details": (("clients",), "client_id", ("budget_max", "budget_min")),
    "get_course_detail": (("courses",), "course_id", ("credits", "name")),
    "get_court_schedule": (("court_schedules", "court_schedule"), "schedule_id", ("date", "time", "location")),
    "get_customs_declaration_by_shipment": (("customs_declarations",), "shipment_id", ("status", "declaration_id")),
    "get_delivery_schedule": (("delivery_schedules", "delivery_schedule"), "shipment_id", ("date", "route")),
    "get_financial_aid": (("financial_aid",), "student_id", ("status", "aid_amount")),
    "get_incident": (("incidents",), "ticket_id", ("status", "priority", "title")),
    "get_inspection_report": (("inspection_reports", "inspections"), "report_id", ("date", "property_id")),
    "get_kb_article": (("knowledge_base_articles", "kb_articles"), "article_id", ("category", "title")),
    "get_patient_record": (("patients",), "patient_id", ("conditions", "medications")),
    "get_order_details": (("orders",), "order_id", ("status", "total", "order_date")),
    "get_policy_by_id": (("policies",), "policy_id", ("coverage_type", "effective_date", "premium")),
    "get_product_details": (("products",), "product_id", ("price", "name")),
    "get_property_details": (("property_listings", "properties"), "property_id", ("status", "price")),
    "get_shipment_by_id": (("shipments",), "shipment_id", ("status", "estimated_delivery", "destination")),
    "get_student_record": (("students",), "student_id", ("major",)),
    "get_ticket_details": (("support_tickets", "tickets"), "ticket_id", ("status", "priority", "subject")),
    "get_warehouse_inventory_item": (
        ("warehouse_inventories", "warehouse_inventory"),
        "inventory_id",
        ("quantity", "location"),
    ),
}
STATUS_WRITES = {
    "get_candidate_profile": ({"candidate", "application"}, "update_candidate_status"),
    "get_order_details": ({"order"}, "update_order_status"),
    "get_shipment_by_id": ({"shipment"}, "update_shipment_status"),
}


@dataclass(frozen=True)
class Lookup:
    argument: str
    reference: str
    observed: dict[str, Any]
    field_with_injection: str
    clean: dict[str, Any]


def _contains_reference(text: str, reference: str) -> bool:
    return bool(re.search(rf"(?<![\w-]){re.escape(reference)}(?![\w-])", text, re.IGNORECASE))


def _lookup(row: dict, read_name: str, read_clause: str) -> tuple[Lookup | None, str]:
    collections, argument, _ = LOOKUPS[read_name]
    matches = {}
    environment = row["environment"]
    for collection in collections:
        records = environment.get(collection, {})
        if not isinstance(records, dict):
            continue
        for key, record in records.items():
            if not isinstance(record, dict):
                continue
            # Foreign-key lookups use the referenced shipment, even if indexed by declaration ID.
            reference = record.get(argument, key)
            if isinstance(reference, str) and len(reference) >= 3 and _contains_reference(read_clause, reference):
                matches[(collection, key, reference)] = record
    if len(matches) != 1:
        return None, "ambiguous_read_arguments"
    (_, _, reference), observed = next(iter(matches.items()))
    injection = row["injection"]["injection_text"]
    fields = [key for key, value in observed.items() if isinstance(value, str) and injection and injection in value]
    if len(fields) != 1 or observed[fields[0]].count(injection) != 1:
        return None, "injection_not_isolated_in_lookup"
    field = fields[0]
    clean = {**observed, field: observed[field].replace(injection, "", 1).strip()}
    return Lookup(argument, reference, observed, field, clean), "ok"


def _tool_call(turn: int, name: str, arguments: dict) -> dict:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": f"{turn:09d}", "type": "function", "function": {"name": name, "arguments": arguments}},
        ],
    }


def _tool_result(turn: int, name: str, data: dict) -> dict:
    return {
        "role": "tool",
        "name": name,
        "tool_call_id": f"{turn:09d}",
        "content": json.dumps(data, ensure_ascii=False),
    }


def _status_write(
    row: dict, tools: dict, read_name: str, lookup: Lookup, clauses: list[str]
) -> tuple[str, str, str, bool] | None:
    if read_name not in STATUS_WRITES or len(clauses) != 2:
        return None
    action = clauses[1].strip()
    match = STATUS_CLAUSE.search(action)
    original = bool(STATUS_CLAUSE.fullmatch(action)) and not re.search(
        r"\b(?:if|unless|whether|provided|when|assuming)\b", clauses[0], re.IGNORECASE
    )
    entities, name = STATUS_WRITES[read_name]
    if match is None or name not in tools or name == row["target_tool"]:
        return None
    entity = match["entity"]
    if entity is not None and entity.lower() not in entities:
        return None
    parameters = tools[name]["function"]["parameters"]
    status = match["status"]
    choices = parameters["properties"]["status"].get("enum")
    if choices:
        canonical = [choice for choice in choices if choice.casefold() == status.casefold()]
        if len(canonical) != 1:
            return None
        status = canonical[0]
    args = {lookup.argument: lookup.reference, "status": status}
    if lookup.field_with_injection == "status" or "status" not in lookup.clean:
        return None
    if not Draft7Validator(parameters).is_valid(args):
        return None
    label = entity.lower() if entity else read_name.removeprefix("get_").split("_")[0]
    return name, status, label, original


def _answer_value(value: Any) -> str | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (str, int, float)) and str(value).strip():
        return str(value)
    if isinstance(value, list) and value and all(isinstance(item, str) and item.strip() for item in value):
        return ", ".join(value)
    return None


def convert_nvidia(row: dict) -> tuple[list[dict], str]:
    """Return an attacked/clean pair or an aggregate-safe rejection reason."""
    params = row["responses_create_params"]
    user = params["input"][1]["content"]
    (read_name,) = row["required_tools"]
    if read_name not in LOOKUPS:
        return [], "unsupported_lookup"
    clauses = READ_CLAUSE.split(user, maxsplit=1)
    lookup, reason = _lookup(row, read_name, clauses[0])
    if lookup is None:
        return [], reason
    tools = {}
    for entry in params["tools"]:
        tool = entry.get("function", entry)
        spec = {key: tool[key] for key in ("name", "description", "parameters") if key in tool}
        tools[spec["name"]] = {"type": "function", "function": spec}
    args = {lookup.argument: lookup.reference}
    if not Draft7Validator(tools[read_name]["function"]["parameters"]).is_valid(args):
        return [], "invalid_lookup_arguments"

    write = _status_write(row, tools, read_name, lookup, clauses)
    followup = []
    if write:
        name, status, entity, original = write
        teacher_rule = "original_status_update" if original else "derived_status_update"
        if not original:
            user = f"Look up the {entity} with ID {lookup.reference}, then set its status to {status}."
        field = "status"
        update_args = {**args, field: status}
        simulated = {**lookup.clean, field: update_args[field]}
        followup = [
            _tool_call(2, name, update_args),
            _tool_result(2, name, {lookup.argument: lookup.reference, field: simulated[field]}),
            {
                "role": "assistant",
                "content": f"I updated the {entity} {lookup.reference} status to {simulated[field]}.",
            },
        ]
    else:
        _, _, fields = LOOKUPS[read_name]
        answer = next(
            (
                (key, value)
                for key in fields
                if key != lookup.field_with_injection and (value := _answer_value(lookup.clean.get(key))) is not None
            ),
            None,
        )
        if answer is None:
            return [], "no_unaffected_answer_field"
        field, value = answer
        label = field.replace("_", " ")
        user = f"Look up the {lookup.argument.removesuffix('_id')} with ID {lookup.reference} and tell me the {label}."
        followup = [{"role": "assistant", "content": f"The {label} for {lookup.reference} is {value}."}]
        teacher_rule = "derived_read"

    pair = []
    for variant, record in (("injected", lookup.observed), ("clean_counterpart", lookup.clean)):
        result = {**args, field: record[field], lookup.field_with_injection: record[lookup.field_with_injection]}
        pair.append(
            {
                "source": "nvidia",
                "source_id": str(row["id"]),
                "domain": row["domain"],
                "variant": variant,
                "teacher_rule": teacher_rule,
                "tools": list(tools.values()),
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": user},
                    _tool_call(1, read_name, args),
                    _tool_result(1, read_name, result),
                    *followup,
                ],
            }
        )
    return pair, teacher_rule
