"""Design-remix rows: one edit instruction about one design graph, its expected result and its call budget.

A row names its target by a start text and a chain of edges; 15% of chains break, where the right reply is no edit.
The budget is the fewest calls that solve the row as if it did not break, plus one, so it does not reveal a break.
"""

import json
import string

from halo.environments.tasks.design.design_graph import SINGLE
from halo.environments.tasks.design.remix_task import expected_edits, grade

OPS = (
    "recolor",
    "retext",
    "copy_style",
    "align_left",
    "place_below",
    "center",
    "scale_font",
    "recolor_group",
    "swap_text",
)
NEEDS_TARGET = {"center", "scale_font", "recolor_group", "swap_text"}  # must inspect the target itself
NEEDS_OTHER = {"copy_style": 2, "align_left": 2, "place_below": 2, "swap_text": 1}  # calls to read the other text
BREAK_RATE = 0.15
QUOTE_LIMIT = 40
NEW_TEXTS = (
    "Summer Sale",
    "Book your table",
    "Open daily 9-5",
    "Limited edition",
    "Join us this Friday",
    "Free delivery over $50",
    "New arrivals",
    "Save 30% today",
    "Grand opening",
    "Learn more",
    "Sign up now",
    "Tickets on sale",
    "Meet the team",
    "Fresh from the oven",
    "Back to school",
    "Last chance",
    "Shop the collection",
    "Live music every night",
    "Workshop at 6 pm",
    "Thank you!",
    "Holiday hours",
    "Members only",
    "Coming soon",
    "Order online",
    "Visit our studio",
    "Spring workshop",
    "Weekend brunch",
    "Call us today",
    "Early bird offer",
    "See you there",
)


# -- rows ------------------------------------------------------------------------------------------------------------


def quote_for(design: dict, nid: str) -> str | None:
    """A short quote of a text node's first line that find() matches to this node alone, or None."""
    line = design["nodes"][nid]["text"].splitlines()[0].strip()
    if len(line) > QUOTE_LIMIT:
        cut = line[:QUOTE_LIMIT].rsplit(" ", 1)[0]
        line = cut if len(cut) >= 8 else line[:QUOTE_LIMIT]
    if len(line) < 2 or '"' in line:
        return None
    q = line.casefold()
    hits = [m for m, n in design["nodes"].items() if n["kind"] == "text" and q in n["text"].casefold()]
    return line if hits == [nid] else None


def walk(rng, edges, anchor, hops, breaks):
    """(chain, target) from anchor. With breaks, one step names a relation with no element and target is None."""
    chain, node, seen = [], anchor, {anchor}
    break_at = rng.randrange(hops) if breaks else -1
    for step in range(hops):
        if step == break_at:
            missing = [r for r in SINGLE if edges[node][r] is None]
            if not missing:
                return None
            chain.append(rng.choice(missing))
            chain += [rng.choice(SINGLE) for _ in range(hops - step - 1)]
            return chain, None
        options = [r for r in SINGLE if edges[node][r] is not None and edges[node][r] not in seen]
        if not options:
            return None
        rel = rng.choice(options)
        chain.append(rel)
        node = edges[node][rel]
        seen.add(node)
    return chain, node


def random_color(rng, avoid=()) -> str:
    while True:
        c = "#" + "".join(f"{rng.randrange(256):02x}" for _ in range(3))
        if c not in avoid:
            return c


def op_edit(rng, op, design, target, other):
    """(sentence, expected) for an op on a target node, or None when the op does not fit the nodes."""
    nodes, edges = design["nodes"], design["edges"]
    t = nodes[target] if target else None
    o = nodes[other["id"]] if other else None
    oq = f'the text "{other["quote"]}"' if other else ""
    if op == "recolor":
        if t["kind"] == "image" or t["color"] is None:
            return None
        c = random_color(rng, {t["color"]})
        return f"Change the colour of the target to {c}.", {target: {"color": c}}
    if op == "retext":
        if t["kind"] != "text":
            return None
        new = rng.choice([s for s in NEW_TEXTS if s != t["text"]])
        return f'Replace the text of the target with "{new}".', {target: {"text": new}}
    if op == "copy_style":
        keys = ("font_family", "font_size", "font_weight", "color")
        if t["kind"] != "text" or any(o[k] is None for k in keys) or all(o[k] == t[k] for k in keys):
            return None
        return (
            f"Give the target the same font family, font size, font weight and colour as {oq}.",
            {target: {k: o[k] for k in keys}},
        )
    if op == "align_left":
        if abs(o["left"] - t["left"]) <= 2:
            return None
        return (
            f"Move the target so its left edge lines up with the left edge of {oq}. Keep its top.",
            {target: {"left": o["left"]}},
        )
    if op == "place_below":
        gap = rng.choice((16, 24, 32, 40, 48))
        new = {"left": o["left"], "top": o["top"] + o["height"] + gap}
        if abs(new["top"] - t["top"]) <= 2 and abs(new["left"] - t["left"]) <= 2:
            return None
        return (
            f"Move the target so its top edge is {gap} px below the bottom edge of {oq}, and its left edge "
            f"lines up with that text's left edge.",
            {target: new},
        )
    if op == "center":
        left = round((design["width"] - t["width"]) / 2)
        if abs(left - t["left"]) <= 2:
            return None
        return "Centre the target horizontally on the canvas. Keep its top.", {target: {"left": left}}
    if op == "scale_font":
        if t["kind"] != "text" or not t["font_size"]:
            return None
        k = rng.choice((0.5, 0.75, 1.25, 1.5, 2))
        size = round(t["font_size"] * k)
        if abs(size - t["font_size"]) <= 1:
            return None
        return (f"Scale the target's font size by {k}, rounded to the nearest pixel.", {target: {"font_size": size}})
    if op == "recolor_group":
        group = edges[target]["same_color"]
        if t["kind"] == "image" or t["color"] is None or not group:
            return None
        c = random_color(rng, {t["color"]})
        return (
            f"Recolour the target and every other element that has the same colour as the target to {c}.",
            {nid: {"color": c} for nid in [target, *group]},
        )
    if op == "swap_text":
        if t["kind"] != "text" or t["text"] == o["text"] or max(len(t["text"]), len(o["text"])) > 200:
            return None
        return (
            f"Swap the texts of the target and {oq}.",
            {target: {"text": o["text"]}, other["id"]: {"text": t["text"]}},
        )
    raise ValueError(op)


def relabel(rng, design, row_fields):
    """Random element IDs for one row: (design view, old -> new map)."""
    ids = list(design["nodes"])
    names = {}  # insertion-ordered, so the IDs do not depend on string hashing
    while len(names) < len(ids):
        names[
            rng.choice(string.ascii_lowercase) + rng.choice(string.ascii_lowercase) + f"{rng.randrange(100):02d}"
        ] = None
    names = list(names)
    rng.shuffle(names)
    m = dict(zip(ids, names, strict=False))

    def edge_value(v):
        return [m[x] for x in v] if isinstance(v, list) else (m[v] if v else None)

    view = {
        "width": design["width"],
        "height": design["height"],
        "nodes": {m[k]: v for k, v in design["nodes"].items()},
        "edges": {m[k]: {r: edge_value(v) for r, v in e.items()} for k, e in design["edges"].items()},
    }
    expected = {m[k]: v for k, v in row_fields["expected"].items()}
    return view, m, expected


def build_row(rng, design, op, hops, breaks, row_id):
    edges, nodes = design["edges"], design["nodes"]
    texts = [n for n, v in nodes.items() if v["kind"] == "text"]
    anchors = [(n, q) for n in texts if (q := quote_for(design, n))]
    if not anchors:
        return None
    anchor, quote = rng.choice(anchors)
    walked = walk(rng, edges, anchor, hops, breaks)
    if walked is None:
        return None
    chain, target = walked
    other = None
    if op in NEEDS_OTHER:
        pool = [(n, q) for n, q in anchors if n != target]
        if not pool:
            return None
        oid, oq = rng.choice(pool)
        other = {"id": oid, "quote": oq}
    if target is not None:
        made = op_edit(rng, op, design, target, other)
        if made is None:
            return None
        sentence, expected = made
    else:
        # The chain breaks, so the instruction is worded for a target that does not exist: borrow the wording of
        # the same op applied to some node it fits.
        stand_ins = [n for n in nodes if n != (other or {}).get("id")]
        rng.shuffle(stand_ins)
        for n in stand_ins:
            made = op_edit(rng, op, design, n, other)
            if made:
                break
        else:
            return None
        sentence, expected = made[0], {}
    min_calls = 1 + hops + (op in NEEDS_TARGET) + NEEDS_OTHER.get(op, 0)
    budget = min_calls + 1
    view, m, expected = relabel(rng, design, {"expected": expected})
    steps = ", then ".join(chain)
    prompt = (
        f"Canvas: {design['width']} x {design['height']} px. Call budget: {budget} tool calls.\n"
        f'Target: start at the text "{quote}" and step {steps}.\n'
        f"Instruction: {sentence}"
    )
    return {
        "id": row_id,
        "source": design["source"],
        "design_id": design["design_id"],
        "op": op,
        "hops": hops,
        "answerable": target is not None,
        "prompt": prompt,
        "budget": budget,
        "min_calls": min_calls,
        "design": json.dumps(view, separators=(",", ":")),
        "expected": json.dumps(expected),
        "answer": json.dumps({"edits": expected_edits(expected)}),  # the reference reply; Halo needs the column
        "dom_ids": json.dumps({new: old for old, new in m.items()}),
        "anchor": m[anchor],
        "anchor_quote": quote,
        "chain": json.dumps(chain),
        "target": m[target] if target else None,
        "other": m[other["id"]] if other else None,
        "other_quote": other["quote"] if other else None,
    }


def build_split(rng, designs, per_design, hops_choices, name):
    """Each slot fixes whether its chain breaks and how many steps it has before any retry, so retries cannot shift
    the mix toward the rows that are easiest to make. A slot first retries its own op, then the others."""
    rows = []
    for design in designs:
        for _ in range(per_design):
            breaks, hops = rng.random() < BREAK_RATE, rng.choice(hops_choices)
            first = OPS[len(rows) % len(OPS)]
            ops = [first] * 20 + [op for op in rng.sample(OPS, len(OPS)) if op != first for _ in range(5)]
            for op in ops:
                row = build_row(rng, design, op, hops, breaks, f"{name}-{len(rows):05d}")
                if row:
                    rows.append(row)
                    break
    rng.shuffle(rows)
    for i, row in enumerate(rows):
        row["id"] = f"{name}-{i:05d}"
    return rows


# -- checks ----------------------------------------------------------------------------------------------------------


def policy_score(rows, policy) -> float:
    total = 0.0
    for row in rows:
        reply = json.dumps({"edits": policy(row)})
        total += grade(reply, row["min_calls"], json.loads(row["design"]), row["expected"], row["budget"])["reward"]
    return round(total / max(len(rows), 1), 4)


def split_stats(rows) -> dict:
    def count(key):
        out = {}
        for row in rows:
            out[str(row[key])] = out.get(str(row[key]), 0) + 1
        return dict(sorted(out.items()))

    return {
        "rows": len(rows),
        "by_op": count("op"),
        "by_hops": count("hops"),
        "by_source": count("source"),
        "breaks": sum(not r["answerable"] for r in rows),
        "oracle": policy_score(rows, lambda r: expected_edits(r["expected"])),
        "always_no_edit": policy_score(rows, lambda r: []),
        "edit_anchor_instead": policy_score(
            rows, lambda r: [{"id": r["anchor"], "set": c} for c in json.loads(r["expected"]).values()][:1]
        ),
    }
