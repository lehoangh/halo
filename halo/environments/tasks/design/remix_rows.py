"""Design-remix rows: one edit instruction about one design graph, its expected result and its call budget.

A row names its target by a start text and a chain of edges; 15% of chains break, where the right reply is no edit.
The budget is the fewest calls that solve the row as if it did not break, plus one, so it does not reveal a break.
``AURA_OPS`` are the edits Aura's editor offers (aura.build/learn/how-to-design), two of them absent from ``OPS``.
"""

import json
import string

from halo.environments.tasks.design.design_graph import SINGLE
from halo.environments.tasks.design.remix_task import MAX_TURNS, expected_edits, grade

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
AURA_OPS = (
    "retext",
    "recolor",
    "recolor_group",
    "scale_font",
    "align_left",
    "place_below",
    "center",
    "refont_group",
    "restyle_headings",
)
NEEDS_TARGET = {"center", "scale_font", "recolor_group", "swap_text", "refont_group", "restyle_headings"}
NEEDS_OTHER = {"copy_style": 2, "align_left": 2, "place_below": 2, "swap_text": 1}  # calls to read the other text
BREAK_RATE = 0.15
QUOTE_LIMIT = 40
HEADING_PX = 20  # Aura's heading font style: text larger than 20 px
FONT_CHOICES = (
    "Inter",
    "Geist",
    "Playfair Display",
    "Instrument Serif",
    "Space Grotesk",
    "DM Sans",
    "Manrope",
    "Sora",
    "Outfit",
    "JetBrains Mono",
)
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


def other_font(rng, family: str) -> str:
    return rng.choice([f for f in FONT_CHOICES if f.casefold() != family.casefold()])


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
    if op in ("refont_group", "restyle_headings"):
        group = edges[target]["same_font"]
        if t["kind"] != "text" or not t["font_family"] or not group:
            return None
        family = other_font(rng, t["font_family"])
        if op == "refont_group":
            return (
                f"Change the font family of the target and every other element that has the same font family as the "
                f'target to "{family}".',
                {nid: {"font_family": family} for nid in [target, *group]},
            )
        members = [target, *group]
        heads = [nid for nid in members if (nodes[nid]["font_size"] or 0) > HEADING_PX]
        if not heads or len(heads) == len(members):
            return None
        return (
            f"Headings are texts larger than {HEADING_PX} px. Among the target and every other element that has the "
            f'same font family as the target, change the font family of the headings to "{family}".',
            {nid: {"font_family": family} for nid in heads},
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


def reading_calls(op, design, node) -> int:
    """Calls after the chain: inspecting the target and reading the other text, plus, for restyle_headings,
    inspecting every element that shares the target's font to read its size."""
    group = len(design["edges"][node]["same_font"]) if op == "restyle_headings" else 0
    return (op in NEEDS_TARGET) + NEEDS_OTHER.get(op, 0) + group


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
        subject = target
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
        sentence, expected, subject = made[0], {}, n
    min_calls = 1 + hops + reading_calls(op, design, subject)
    budget = min_calls + 1
    if budget + 1 > MAX_TURNS:  # the calls and the answer must fit the episode
        return None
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


def build_split(rng, designs, per_design, hops_choices, name, ops=OPS):
    """Each slot fixes whether its chain breaks and how many steps it has before any retry, so retries cannot shift
    the mix toward the rows that are easiest to make. A slot first retries its own op, then the others."""
    rows = []
    for design in designs:
        for _ in range(per_design):
            breaks, hops = rng.random() < BREAK_RATE, rng.choice(hops_choices)
            first = ops[len(rows) % len(ops)]
            tries = [first] * 20 + [op for op in rng.sample(ops, len(ops)) if op != first for _ in range(5)]
            for op in tries:
                row = build_row(rng, design, op, hops, breaks, f"{name}-{len(rows):05d}")
                if row:
                    rows.append(row)
                    break
    rng.shuffle(rows)
    for i, row in enumerate(rows):
        row["id"] = f"{name}-{i:05d}"
    return rows


def build_clause_split(rng, designs, per_design: int, hops_choices, name: str, ops, add_clause) -> list[dict]:
    """Rows that all carry the clause ``add_clause(rng, row)`` adds after the edit (None when a row cannot take it).
    Each slot fixes whether its chain breaks and its steps before any retry, then tries ops until a row takes the
    clause, so a design the clause rarely fits gives fewer rows."""
    rows = []
    for design in designs:
        for _ in range(per_design):
            breaks, hops = rng.random() < BREAK_RATE, rng.choice(hops_choices)
            first = ops[len(rows) % len(ops)]
            for op in [first] * 10 + [op for op in rng.sample(ops, len(ops)) for _ in range(3)]:
                row = build_row(rng, design, op, hops, breaks, f"{name}-pending")
                row = add_clause(rng, row) if row else None
                if row:
                    rows.append(row)
                    break
    rng.shuffle(rows)
    for i, row in enumerate(rows):
        row["id"] = f"{name}-{i:05d}"
    return rows


# -- checks ----------------------------------------------------------------------------------------------------------


def policy_score(rows, policy) -> float:
    """Mean reward of a policy that maps a row to its full reply (a dict)."""
    total = 0.0
    for row in rows:
        reply = json.dumps(policy(row))
        total += grade(
            reply,
            row["min_calls"],
            json.loads(row["design"]),
            row["expected"],
            row["budget"],
            row.get("expected_animations"),
            row.get("expected_scene"),
        )["reward"]
    return round(total / max(len(rows), 1), 4)


def split_stats(rows) -> dict:
    def count(key):
        out = {}
        for row in rows:
            out[str(row[key])] = out.get(str(row[key]), 0) + 1
        return dict(sorted(out.items()))

    def with_animations(row, edits, animations):
        return {"edits": edits, "animations": animations} if row.get("expected_animations") else {"edits": edits}

    stats = {
        "rows": len(rows),
        "by_op": count("op"),
        "by_hops": count("hops"),
        "by_source": count("source"),
        "breaks": sum(not r["answerable"] for r in rows),
        "oracle": policy_score(rows, lambda r: json.loads(r["answer"])),
        "always_no_edit": policy_score(rows, lambda r: {"edits": []}),
        "edit_anchor_instead": policy_score(
            rows,
            lambda r: {"edits": [{"id": r["anchor"], "set": c} for c in json.loads(r["expected"]).values()][:1]},
        ),
    }
    if any(r.get("expected_animations") is not None for r in rows):
        stats["animated"] = sum(r.get("expected_animations") is not None for r in rows)
        stats["by_effect"] = count("effect")
        stats["edits_right_animation_missing"] = policy_score(
            rows, lambda r: with_animations(r, expected_edits(r["expected"]), [])
        )
    return stats


# -- entrance animations ---------------------------------------------------------------------------------------------

# Each effect is a set of fromTo tweens, (property, from, to); every one ends at the element's own state.
EFFECTS = {
    "fade in": (("opacity", 0, 1),),
    "rise in": (("y", 40, 0), ("opacity", 0, 1)),
    "drop in": (("y", -40, 0), ("opacity", 0, 1)),
    "slide in from the left": (("x", -80, 0), ("opacity", 0, 1)),
    "slide in from the right": (("x", 80, 0), ("opacity", 0, 1)),
    "pop in": (("scale", 0.6, 1), ("opacity", 0, 1)),
    "spin in": (("rotation", -90, 0), ("opacity", 0, 1)),
}
ANIMATION_EASES = ("none", "power1.out", "power2.out", "power3.out", "power2.inOut", "sine.out", "back.out")
DURATIONS = (0.4, 0.5, 0.6, 0.8, 1.0, 1.2)
STARTS = (0, 0, 0.2, 0.3, 0.5, 1.0)
STAGGERS = (0.1, 0.15, 0.2, 0.3)
DEFAULT_EASE_RATE = 0.25  # instructions that name no ease, so the reply takes GSAP's default (power1.out)
ANIMATION_FORMAT = (
    'Reply with {"edits": [...], "animations": [...]}. Each animation is a GSAP fromTo tween on one element and one '
    'property: {"id", "property", "from", "to", "duration", "delay", "ease"}, all on one timeline, where delay is '
    "the tween's start time in seconds. If the target does not exist, reply with no edits and no animations."
)


def effect_words(effect: str) -> str:
    return " and ".join(f"{prop} from {a} to {b}" for prop, a, b in EFFECTS[effect])


def add_animation(rng, row: dict) -> dict:
    """The row with an entrance-animation clause after its edit: the target (and, for swap_text, the other text a
    stagger later) plays one effect. Over a broken chain the clause stays and the expected spec is empty. The call
    budget does not change: the clause names only elements the edit already reaches."""
    effect = rng.choice(sorted(EFFECTS))
    duration, start = rng.choice(DURATIONS), rng.choice(STARTS)
    named = rng.random() >= DEFAULT_EASE_RATE
    ease = rng.choice(ANIMATION_EASES) if named else "power1.out"
    ease_words = f'with ease "{ease}"' if named else "with GSAP's default ease"
    when = "at the start of the timeline" if start == 0 else f"{start} s into the timeline"
    sentence = (
        f'Then animate the target in: "{effect}", which tweens {effect_words(effect)}, over {duration} s '
        f"{ease_words}, starting {when}."
    )
    starts = {row["target"]: start} if row["target"] else {}
    if row["op"] == "swap_text":
        stagger = rng.choice(STAGGERS)
        sentence += (
            f' Then animate the text "{row["other_quote"]}" the same way, starting {stagger} s after the target.'
        )
        if row["target"]:
            starts[row["other"]] = round(start + stagger, 3)
    tweens = [
        {"id": nid, "property": prop, "from": a, "to": b, "duration": duration, "delay": t, "ease": ease}
        for nid, t in starts.items()
        for prop, a, b in EFFECTS[effect]
    ]
    out = dict(row)
    out["prompt"] = f"{row['prompt']}\nAnimation: {sentence}\n{ANIMATION_FORMAT}"
    out["effect"] = effect
    out["expected_animations"] = json.dumps(tweens)
    out["answer"] = json.dumps({"edits": expected_edits(row["expected"]), "animations": tweens})
    return out


def build_animated_split(rng, designs, per_design, hops_choices, name, rate: float) -> list[dict]:
    """build_split's rows, a ``rate`` share of them with an animation clause (add_animation). The other rows carry
    ``expected_animations: None`` and ``effect: None``, so every row has the columns and grades as a plain row."""
    rows = []
    for row in build_split(rng, designs, per_design, hops_choices, name):
        if rng.random() < rate:
            rows.append(add_animation(rng, row))
        else:
            rows.append({**row, "effect": None, "expected_animations": None})
    return rows
