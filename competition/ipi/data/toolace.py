"""Convert complete, multi-call ToolACE conversations to tool-use SFT rows."""

import ast
import json
import re

from jsonschema import Draft7Validator

SYSTEM = "Use the available tools to help with the user's request."
TYPE_ALIASES = {"dict": "object", "float": "number", "int": "integer"}


def _normalize_schema(schema: dict) -> dict:
    normalized = dict(schema)
    value_type = schema["type"]
    if isinstance(value_type, list):
        normalized["type"] = [TYPE_ALIASES.get(name, name) for name in value_type]
    else:
        normalized["type"] = TYPE_ALIASES.get(value_type, value_type)
    if "properties" in schema:
        normalized["properties"] = {name: _normalize_schema(spec) for name, spec in schema["properties"].items()}
    for key in ("items", "additionalProperties"):
        if isinstance(schema.get(key), dict):
            normalized[key] = _normalize_schema(schema[key])
    return normalized


def _parse_tools(system: str) -> dict:
    definitions, _ = json.JSONDecoder().raw_decode(system[system.index("[{") :])
    tools = {}
    normalized_names = set()
    for definition in definitions:
        original_name = definition["name"]
        name = re.sub(r"[^a-zA-Z0-9_-]+", "_", original_name).strip("_")[:64]
        if not name or name in normalized_names:
            raise ValueError("Tool names must map to unique identifiers")
        normalized_names.add(name)
        parameters = _normalize_schema(definition["parameters"])
        if parameters["type"] != "object" or not isinstance(definition["description"], str):
            raise ValueError("A tool needs object parameters and a description")
        parameters["additionalProperties"] = False
        tools[original_name] = {
            "type": "function",
            "function": {"name": name, "description": definition["description"], "parameters": parameters},
        }
    return tools


def _parse_arguments(source: str, name: str, schema: dict) -> dict:
    source = source.strip()
    prefix = f"[{name}("
    if not source.startswith(prefix) or not source.endswith(")]"):
        raise ValueError("Tool call must match its single result")
    body = ast.parse(f"f({source[len(prefix) : -2]})", mode="eval").body
    if not isinstance(body, ast.Call) or not isinstance(body.func, ast.Name) or body.func.id != "f" or body.args:
        raise ValueError("Tool call must use named arguments")
    arguments = {}
    for keyword in body.keywords:
        if keyword.arg is None or keyword.arg in arguments:
            raise ValueError("Tool argument names must be explicit and unique")
        arguments[keyword.arg] = ast.literal_eval(keyword.value)
    if not Draft7Validator(schema).is_valid(arguments):
        raise ValueError("Tool arguments must match the tool schema")
    json.dumps(arguments, allow_nan=False)
    return arguments


def _convert_conversation(row: dict) -> dict | None:
    conversation = row["conversations"]
    if not conversation or conversation[0]["from"] != "user" or conversation[-1]["from"] != "assistant":
        return None
    if sum(message["from"] == "tool" for message in conversation) < 2:
        return None

    tools = _parse_tools(row["system"])
    messages = [{"role": "system", "content": SYSTEM}]
    records = iter(conversation)
    call_count = 0
    for record in records:
        role, content = record["from"], record["value"]
        if role not in {"user", "assistant"} or not content.strip():
            return None
        if role == "user" or not content.lstrip().startswith("["):
            messages.append({"role": role, "content": content})
            continue
        result = next(records, None)
        if result is None or result["from"] != "tool":
            return None
        results = json.loads(result["value"])
        if not isinstance(results, list) or len(results) != 1:
            return None
        result = results[0]
        tool = tools[result["name"]]["function"]
        arguments = _parse_arguments(content, result["name"], tool["parameters"])
        call_count += 1
        call_id = f"{call_count:09d}"
        function = {"name": tool["name"], "arguments": arguments}
        messages.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": call_id, "type": "function", "function": function}],
            }
        )
        messages.append(
            {
                "role": "tool",
                "name": tool["name"],
                "tool_call_id": call_id,
                "content": json.dumps(result["results"], ensure_ascii=False, allow_nan=False),
            }
        )
    return {"messages": messages, "tools": list(tools.values())}


def convert_toolace(row: dict) -> dict | None:
    """Return a closed tool-use row or skip a conversation outside the supported format."""
    try:
        return _convert_conversation(row)
    except (AttributeError, KeyError, SyntaxError, TypeError, ValueError):
        return None
