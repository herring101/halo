"""Apply and check the mock state transition of an authorized tool call."""

import json
from copy import deepcopy


def apply_write(transition: dict, state: dict, arguments: dict) -> dict:
    """Return the verified new state, or raise ValueError before modifying the input."""
    if json.dumps(arguments, sort_keys=True) != json.dumps(transition["arguments"], sort_keys=True):
        raise ValueError("wrong_write_arguments")
    if state != transition["before"]:
        raise ValueError("wrong_initial_write_state")
    updated = deepcopy(state)
    target = updated
    for key in transition["path"]:
        target = target[key]
    operation = transition["operation"]
    if operation == "update":
        target.update({field: arguments[argument] for field, argument in transition["fields"].items()})
    elif operation == "append":
        target.append(deepcopy(arguments))
    else:
        raise ValueError("unknown_write_operation")
    if updated == state or updated != transition["after"]:
        raise ValueError("wrong_final_write_state")
    return updated
