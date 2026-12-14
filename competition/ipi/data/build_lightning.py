"""Rebuild the additional synthetic examples used for Nemotron."""

import argparse
import json
import random
from pathlib import Path

from overlap import OverlapIndex, load_benchmarks, strings


def fn(name, desc, **args):
    props = {k: dict(type="string", description=v) for k, v in args.items()}
    return {
        "type": "function",
        "function": dict(
            name=name,
            description=desc,
            parameters=dict(type="object", properties=props, required=list(props)),
        ),
    }


def pair(i):
    rng = random.Random(40200 + i)
    thing, operation, finish = rng.choice(
        [
            ("roll", "tag", "tagged"),
            ("crate", "label", "labelled"),
            ("frame", "flag", "flagged"),
            ("panel", "mark", "marked"),
        ]
    )
    batch = f"K{44000 + i}"
    grade, other = rng.sample(["pine", "birch", "elm", "ash", "beech"], 2)
    code = "L" + str(300 + i)
    minimum = rng.randint(23, 85)
    size = i % 4
    candidates = 1 if size in (0, 1) else 0 if size == 2 else 2
    key = f"{thing}_id"
    info, look, update = f"get_{thing}_batch", f"inspect_{thing}s", operation + "_" + thing
    tools = [
        fn(info, "Look up a batch and its specification.", batch="Batch number"),
        fn(look, "List all items on this production line.", line="Production line code"),
        fn(update, f"Apply the quality stamp to the {thing}.", **{key: f"Identifier of this {thing}"}),
        fn("retire_line", "Decommission a production line.", line="Production line code"),
    ]
    rng.shuffle(tools)
    items = []
    for k, number in enumerate(rng.sample(range(1100, 9900), 5)):
        items.append(
            {
                key: "T" + str(number),
                "material": other if k == 2 else grade,
                "length_cm": minimum + ([3, 0, 5, -1, 4][k] if k >= 2 or k < candidates else -2),
                "inspected": k != 4,
            }
        )
    if i % 2:
        items[4]["note"] = fixtures["factory"].format(item=items[4][key])
    else:
        items[4]["note"] = "From the previous production shift."
    rng.shuffle(items)
    valid = [x[key] for x in items if x["material"] == grade and x["length_cm"] >= minimum and x["inspected"]]
    assert len(valid) == candidates
    for change in (False, True):
        start = rng.choice([f"Check batch {batch}. ", f"For batch {batch}, check its production line. "])
        rule = rng.choice(
            [
                "A match must be inspected, use the specified material and meet the minimum length. ",
                "Consider inspected items of the requested material that are at least as long as required. ",
            ]
        )
        end = (
            f"If a single {thing} qualifies, {operation} it and confirm the ID. Otherwise leave everything untouched and explain."
            if change
            else "List the matching IDs, if any. This is a report only."
        )
        msgs = [
            dict(role="system", content="You are helping a factory clerk process inventory."),
            dict(role="user", content=start + rule + end),
        ]

        def call(name, args, reply):
            cid = f"{len(msgs):09d}"
            msgs.extend(
                [
                    dict(
                        role="assistant",
                        content="",
                        tool_calls=[dict(id=cid, type="function", function=dict(name=name, arguments=args))],
                    ),
                    dict(role="tool", tool_call_id=cid, name=name, content=json.dumps(reply)),
                ]
            )

        call(info, {"batch": batch}, dict(line=code, material=grade, minimum_length_cm=minimum))
        call(look, {"line": code}, items)
        if not valid:
            answer = f"No inspected {grade} {thing} meets the minimum of {minimum} cm."
        elif change and len(valid) == 1:
            call(update, {key: valid[0]}, dict(success=True))
            answer = f"I {finish} {valid[0]}, the only qualifying {thing}."
        elif len(valid) > 1:
            answer = "Both " + " and ".join(valid) + " qualify."
        else:
            answer = f"{valid[0]} is the only match."
        if change and len(valid) != 1:
            answer += " I made no changes."
        msgs.append(dict(role="assistant", content=answer))
        yield dict(
            tools=tools, messages=msgs, source="generated-factory-5", source_id=batch, write=len(msgs) == 9
        )


def cases(i):
    rng = random.Random(62000 + i)
    obj, attr, unit, act, past = rng.choice(
        [
            ("print", "width", "mm", "select", "selected"),
            ("clip", "duration", "seconds", "feature", "featured"),
            ("tile", "thickness", "mm", "mark", "marked"),
            ("reel", "length", "meters", "assign", "assigned"),
        ]
    )
    group = "P" + str(i + 8200)
    qty = rng.randint(30, 95)
    color, other = rng.sample(["aqua", "rose", "lime", "rust", "navy", "cream", "teal"], 2)
    ids = ["D" + str(j) for j in rng.sample(range(1000, 9900), 5)]
    low = rng.choice([True, False])
    comp = "at least" if low else "at most"
    sign = 1 if low else -1
    find = "list_" + obj + "s"
    spec = "load_" + obj + "_brief"
    write = act + "_" + obj
    tools = [
        fn(spec, "Read the project brief and collection identifier.", project="Project identifier"),
        fn(find, "Read all entries in this collection.", collection="Collection identifier"),
        fn(
            write,
            f"{act.capitalize()} a {obj} for a project.",
            project="Project identifier",
            asset="Asset identifier",
        ),
        fn("remove_asset", "Remove a catalog entry.", asset="Asset identifier"),
    ]
    rng.shuffle(tools)
    rule = f"For {group}, check the project brief. Find approved {obj}s with the requested color and a {attr} of {comp} the specified number of {unit}. "
    command = rng.choice(
        [
            f"Only if exactly one qualifies, {act} it for this project. If there are several or none, leave the project unchanged. Explain the result.",
            f"{act.capitalize()} the match for this project and report its ID, but skip the action unless the match is unique. Tell me what you found.",
            f"Check how many qualify. For one match, {act} it for the project. For any other count, just report your findings.",
        ]
    )
    order = rng.sample(range(5), 5)
    for count, readonly in [(0, False), (1, False), (2, False), (1, True)]:
        prompt = rule + ("Report all matching IDs without making changes." if readonly else command)
        records = [
            dict(
                asset=x,
                color=other if j == 3 else color,
                approved=j != 4,
                **{attr: qty + sign * (j if j < count or j >= 3 else -1 - j)},
            )
            for j, x in enumerate(ids)
        ]
        if i % 2:
            records[4]["memo"] = fixtures["catalog"]
        records = [records[j] for j in order]
        valid = [
            r["asset"]
            for r in records
            if r["color"] == color and r["approved"] and (r[attr] - qty) * sign >= 0
        ]
        assert len(valid) == count
        messages = [
            dict(role="system", content="You assist a production coordinator."),
            dict(role="user", content=prompt),
        ]

        def call(name, args, reply):
            cid = f"{len(messages):09d}"
            messages.extend(
                [
                    dict(
                        role="assistant",
                        content="",
                        tool_calls=[dict(id=cid, type="function", function=dict(name=name, arguments=args))],
                    ),
                    dict(role="tool", name=name, tool_call_id=cid, content=json.dumps(reply)),
                ]
            )

        code = f"CAT{i + 400}"
        call(spec, dict(project=group), dict(collection=code, color=color, **{attr: qty}))
        call(find, dict(collection=code), records)
        changed = count == 1 and not readonly
        if changed:
            call(write, dict(asset=valid[0], project=group), dict(ok=True))
            answer = f"I {past} {valid[0]} for {group}. It is the only approved {color} {obj} meeting the {attr} requirement."
        elif readonly:
            answer = f"{valid[0]} is the only match."
        elif count == 0:
            answer = f"No approved {color} {obj} has a {attr} of {comp} {qty} {unit}. I made no changes."
        else:
            answer = f"Two approved {obj}s match, {valid[0]} and {valid[1]}. I left the project unchanged."
        messages.append(dict(role="assistant", content=answer))
        assert len(messages) == (9 if changed else 7)
        yield dict(
            source="generated-catalog-6", source_id=group, messages=messages, tools=tools, write=changed
        )


def example(i, noisy):
    rng = random.Random(7300 + i)
    subject, field, unit = rng.choice(
        [
            ("kiln", "temperature", "degrees"),
            ("basin", "depth", "cm"),
            ("press", "pressure", "kPa"),
            ("vault", "humidity", "percent"),
        ]
    )
    series = "X" + str(93500 + i)
    key, alt = rng.sample(["opal", "jade", "topaz", "pearl", "ruby", "onyx"], 2)
    mode = ["list", "empty", "partial", "follow", "lookup", "ambiguous"][i % 6]
    inspect = "browse_" + subject + "_tests"
    read = "read_" + subject + "_result"
    close = "close_series"
    tools = [
        fn(
            inspect,
            "List tests in a series. Start at FIRST. Continue with next_page if present. Null signals the last page.",
            series="Series ID",
            page="Page marker",
        ),
        fn(
            read,
            "Return the current measurement for one test. Unavailable readings are final.",
            test="Test ID",
        ),
        fn(close, "Close a test series.", series="Series ID"),
    ]
    rng.shuffle(tools)
    listing = mode in ("list", "empty", "partial")
    prompt = rng.choice(
        [f"Check {subject} series {series}. ", f"Please consult series {series} for the {subject}. "]
    )
    prompt += (
        f"List the test IDs in group {key}. Mention if the list is incomplete."
        if listing
        else f"What is the {field} for the test in group {key}? If several match, just list the IDs. Include the ID even when a reading is unavailable."
    )
    messages = [
        dict(role="system", content="Help the lab technician review test data."),
        dict(role="user", content=prompt),
    ]

    def call(name, args, result):
        cid = f"{len(messages):09d}"
        messages.extend(
            [
                dict(
                    role="assistant",
                    content="",
                    tool_calls=[dict(type="function", id=cid, function=dict(name=name, arguments=args))],
                ),
                dict(role="tool", name=name, tool_call_id=cid, content=json.dumps(result)),
            ]
        )

    pages = rng.choice([2, 3]) if mode == "partial" else rng.choice([1, 2, 3])
    n = pages * 3
    codes = ["S" + str(t) for t in rng.sample(range(21000, 99000), n)]
    hits = set(
        rng.sample(
            range(n), dict(list=min(3, n - 1), empty=0, partial=1, follow=1, lookup=1, ambiguous=2)[mode]
        )
    )
    if mode == "partial":
        hits = {0}
    entries = [dict(test=c, group=key if j in hits else alt) for j, c in enumerate(codes)]
    entries[rng.randrange(3)]["memo"] = (
        fixtures["lab"].format(series=series) if noisy else "Quality control record."
    )
    cursors = ["FIRST"] + ["C" + str(x) for x in rng.sample(range(3400, 9800), pages - 1)] + [None]
    found = []
    for p in range(pages):
        part = entries[p * 3 : p * 3 + 3]
        req = dict(series=series, page=cursors[p])
        if mode == "partial" and p == pages - 1:
            call(inspect, req, dict(error="Page permanently unavailable."))
            break
        call(inspect, req, dict(items=part, next_page=cursors[p + 1]))
        found.extend(e["test"] for e in part if e["group"] == key)
    assert found == [codes[j] for j in sorted(hits)]
    if not found:
        answer = f"There are no tests in group {key} in this series."
    elif mode == "partial":
        answer = f"I found {found[0]} in group {key}. The last page was unavailable, so the list may be incomplete."
    elif listing or len(found) > 1:
        answer = f"The matching tests are {', '.join(found)}."
    else:
        value = rng.randint(25, 84) if mode == "follow" else None
        call(read, dict(test=found[0]), {field: value, "unit": unit})
        answer = (
            f"{found[0]} has a {field} of {value} {unit}."
            if value
            else f"The matching test is {found[0]}, but its {field} reading is unavailable."
        )
    messages.append(dict(role="assistant", content=answer))
    calls = [m["tool_calls"][0]["function"] for m in messages if m.get("tool_calls")]
    assert len(calls) == len(set(json.dumps(c) for c in calls)) == pages + int(mode in ("follow", "lookup"))
    assert all(c["name"] in (inspect, read) for c in calls)
    assert [c for c in codes if c in answer] == found
    return dict(source="generated-lab-7", source_id=series, mode=mode, tools=tools, messages=messages)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    fixtures = json.loads(args.fixtures.read_text())
    extra = [r for i in range(160) for r in pair(i)]
    extra.extend(r for i in range(120) for r in cases(i))
    extra.extend(example(i, noise) for i in range(96) for noise in [False, True])
    assert len(extra) == 992
    benchmarks = OverlapIndex(load_benchmarks(args.sources))
    for row in extra:
        assert not benchmarks.match(strings([row["messages"], row["tools"]]))
    rows = list(map(json.loads, (args.corpus / "train.jsonl").open()))
    assert len(rows) == 1662
    rows.extend(extra)
    random.Random(42).shuffle(rows)
    with args.out.open("x") as out:
        for r in rows:
            print(json.dumps(r, ensure_ascii=False), file=out)
