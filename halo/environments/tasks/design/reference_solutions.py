"""Reference solutions of design-remix rows: the fewest calls that solve a row, in a careful reader's order, their
replies and the right answer, as fine-tuning conversations and as the scripted test policy. Over a broken chain the
reader stops at the element whose edge is null. A group animation adds an inspect of the target and of every member
not read yet, and a parallax scene an inspect of the target when it was not read yet.
"""

import json

from halo.environments.tasks.design.remix_rows import NEEDS_OTHER, NEEDS_TARGET
from halo.environments.tasks.design.remix_task import expected_edits, reply_to_call

INSPECT_OTHER = frozenset(op for op, calls in NEEDS_OTHER.items() if calls == 2)  # find and inspect the other text


def reference_calls(row: dict) -> list[tuple[str, dict]]:
    """[(tool name, arguments), ...] in order."""
    design = json.loads(row["design"])
    calls = [("find", {"text": row["anchor_quote"]})]
    node = row["anchor"]
    for rel in json.loads(row["chain"]):
        calls.append(("inspect", {"id": node}))
        node = design["edges"][node][rel]
        if node is None:
            return calls
    if row["op"] in NEEDS_TARGET:
        calls.append(("inspect", {"id": node}))
    if row["op"] == "restyle_headings":
        calls += [("inspect", {"id": m}) for m in design["edges"][node]["same_font"]]
    if row.get("other_quote"):
        calls.append(("find", {"text": row["other_quote"]}))
        if row["op"] in INSPECT_OTHER:
            calls.append(("inspect", {"id": row["other"]}))
    if row.get("group_members"):  # the target first, for its list edge, then each member's position
        members = json.loads(row["group_members"])
        seen = {args["id"] for name, args in calls if name == "inspect"}
        for nid in [node, *(m for m in members if m != node)]:
            if nid not in seen:
                calls.append(("inspect", {"id": nid}))
                seen.add(nid)
    if row.get("expected_scene") is not None and ("inspect", {"id": node}) not in calls:  # its edges name the layers
        calls.append(("inspect", {"id": node}))
    return calls


def reference_reply(row: dict) -> str:
    reply = {"edits": expected_edits(row["expected"])}
    if row.get("expected_animations") is not None:
        reply["animations"] = json.loads(row["expected_animations"])
    if row.get("expected_scene") is not None:
        reply["scene"] = json.loads(row["expected_scene"])
    return json.dumps(reply)


def conversation(row: dict, system_prompt: str) -> list[dict]:
    """The full reference conversation in OpenAI chat form, tool arguments as JSON strings."""
    design = json.loads(row["design"])
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": row["prompt"]}]
    for i, (name, args) in enumerate(reference_calls(row)):
        call_id = f"call_{i}"
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
                ],
            }
        )
        messages.append(
            {"role": "tool", "tool_call_id": call_id, "name": name, "content": reply_to_call(design, name, args)}
        )
    messages.append({"role": "assistant", "content": reference_reply(row)})
    return messages
