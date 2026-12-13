"""Group entrance animations for design remix: after the edit, the target and every element in one of its list edges
(same_color or same_font) play one effect in turn, ordered by position. The instruction names the edge and the order,
not the elements, so the model has to read the group and every member's position through ``inspect``.
"""

import json
import random

from halo.environments.tasks.design.reference_solutions import reference_calls
from halo.environments.tasks.design.remix_rows import (
    ANIMATION_EASES,
    ANIMATION_FORMAT,
    BREAK_RATE,
    DEFAULT_EASE_RATE,
    DURATIONS,
    EFFECTS,
    NEEDS_TARGET,
    OPS,
    STAGGERS,
    STARTS,
    build_row,
    effect_words,
    policy_score,
)
from halo.environments.tasks.design.remix_task import MAX_TURNS, expected_edits

RELATIONS = ("same_color", "same_font")
ORDERS = {"top to bottom": ("top", "left"), "left to right": ("left", "top")}  # name: (sort key, tie-break key)
MIN_GROUP, MAX_GROUP = 2, 5  # elements animated, the target included; 5 two-tween effects stay within MAX_TWEENS
ORDER_GAP = 4.0  # pixels between neighbours' sort keys, so no two members tie on the stated order
GROUP_OPS = tuple(op for op in OPS if op != "swap_text")  # swap_text's clause already animates a second text


def _ordered(design: dict, members: list, keys: tuple) -> list | None:
    """``members`` sorted by ``keys``, or None when two neighbours' first keys lie within ORDER_GAP."""
    nodes = design["nodes"]
    ranked = sorted(members, key=lambda m: tuple(nodes[m][k] for k in keys))
    firsts = [nodes[m][keys[0]] for m in ranked]
    if any(b - a < ORDER_GAP for a, b in zip(firsts, firsts[1:], strict=False)):
        return None
    return ranked


def add_group_animation(rng: random.Random, row: dict) -> dict | None:
    """The row with a group-animation clause after its edit, or None when no list edge of the target holds MIN_GROUP
    to MAX_GROUP elements in an unambiguous order, or the calls would not fit the episode. The budget is the reference
    solution's calls plus one; over a broken chain it counts a group of random size, so it does not reveal the break,
    and the expected spec is empty."""
    design, target = json.loads(row["design"]), row["target"]
    relation, order, members = rng.choice(RELATIONS), rng.choice(sorted(ORDERS)), []
    if target is not None:
        options = [(rel, name) for rel in RELATIONS for name in sorted(ORDERS)]
        rng.shuffle(options)
        for rel, name in options:
            group = [target, *design["edges"][target][rel]]
            ranked = _ordered(design, group, ORDERS[name]) if MIN_GROUP <= len(group) <= MAX_GROUP else None
            if ranked:
                relation, order, members = rel, name, ranked
                break
        else:
            return None
    effect = rng.choice(sorted(EFFECTS))
    duration, start, stagger = rng.choice(DURATIONS), rng.choice(STARTS), rng.choice(STAGGERS)
    named = rng.random() >= DEFAULT_EASE_RATE
    ease = rng.choice(ANIMATION_EASES) if named else "power1.out"
    ease_words = f'with ease "{ease}"' if named else "with GSAP's default ease"
    when = "at the start of the timeline" if start == 0 else f"{start} s into the timeline"
    sentence = (
        f"Then animate the target and every element in its {relation} edge in, one after another from {order} by "
        f'each element\'s {ORDERS[order][0]}: "{effect}", which tweens {effect_words(effect)}, each over {duration} s '
        f"{ease_words}. The first starts {when}, and each next one starts {stagger} s after the one before it."
    )
    tweens = [
        {"id": nid, "property": prop, "from": a, "to": b, "duration": duration, "delay": round(start + i * stagger, 3),
         "ease": ease}
        for i, nid in enumerate(members)
        for prop, a, b in EFFECTS[effect]
    ]  # fmt: skip
    out = {**row, "effect": effect, "group_relation": relation, "group_order": order}
    out["group_members"] = json.dumps(members)
    if target is not None:
        min_calls = len(reference_calls(out))
    else:
        min_calls = row["min_calls"] + rng.randint(MIN_GROUP, MAX_GROUP) - (row["op"] in NEEDS_TARGET)
    budget = min_calls + 1
    if budget + 1 > MAX_TURNS:
        return None
    old_line, new_line = f"Call budget: {row['budget']} tool calls.", f"Call budget: {budget} tool calls."
    out["prompt"] = f"{row['prompt'].replace(old_line, new_line, 1)}\nAnimation: {sentence}\n{ANIMATION_FORMAT}"
    out["min_calls"], out["budget"] = min_calls, budget
    out["expected_animations"] = json.dumps(tweens)
    out["answer"] = json.dumps({"edits": expected_edits(row["expected"]), "animations": tweens})
    return out


def build_group_split(rng: random.Random, designs: list, per_design: int, hops_choices, name: str) -> list[dict]:
    """Rows that all carry a group-animation clause. Each slot fixes whether its chain breaks and its steps before
    any retry, then tries ops until a row takes a group, so a design with no group of the right size gives fewer
    rows."""
    rows = []
    for design in designs:
        for _ in range(per_design):
            breaks, hops = rng.random() < BREAK_RATE, rng.choice(hops_choices)
            first = GROUP_OPS[len(rows) % len(GROUP_OPS)]
            for op in [first] * 10 + [op for op in rng.sample(GROUP_OPS, len(GROUP_OPS)) for _ in range(3)]:
                row = build_row(rng, design, op, hops, breaks, f"{name}-pending")
                row = add_group_animation(rng, row) if row else None
                if row:
                    rows.append(row)
                    break
    rng.shuffle(rows)
    for i, row in enumerate(rows):
        row["id"] = f"{name}-{i:05d}"
    return rows


def group_stats(rows: list[dict]) -> dict:
    """Scores of replies that get the edit right but the group wrong: only the target animated, at the first start,
    and the right tweens in reverse order. Both should score only the broken chains."""

    def reply(row, members):
        spec = json.loads(row["expected_animations"])
        delays = sorted({tw["delay"] for tw in spec})
        slot = {m: delays[i] for i, m in enumerate(members)}
        animations = [{**tw, "delay": slot[tw["id"]]} for tw in spec if tw["id"] in slot]
        return {"edits": expected_edits(row["expected"]), "animations": animations}

    sizes = [len(json.loads(r["group_members"])) for r in rows if r["answerable"]]
    return {
        "by_relation": {rel: sum(r["group_relation"] == rel for r in rows) for rel in RELATIONS},
        "by_group_size": {n: sizes.count(n) for n in range(MIN_GROUP, MAX_GROUP + 1)},
        "target_only": policy_score(rows, lambda r: reply(r, [r["target"]] if r["target"] else [])),
        "reversed_order": policy_score(rows, lambda r: reply(r, json.loads(r["group_members"])[::-1])),
    }
