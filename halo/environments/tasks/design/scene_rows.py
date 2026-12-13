"""Design-remix rows that stage a 2.5D parallax scene after the edit: the target and every element in one of its list
edges (same_color or same_font) go on the front layer, the element in one of its single edges on the middle layer, and
one camera move crosses them. The instruction names the edges, not the elements, so the model has to read the target.
"""

import json
import random

from halo.environments.tasks.design.reference_solutions import reference_calls
from halo.environments.tasks.design.remix_rows import NEEDS_TARGET, policy_score
from halo.environments.tasks.design.remix_task import MAX_TURNS, expected_edits
from halo.environments.tasks.design.scene import CAMERA_MOVES, SCENE_FORMAT

FRONT_RELATIONS = ("same_color", "same_font")
MIDDLE_EDGES = ("container", "above", "below", "left", "right")
CAMERA_PX = (20, 30, 40, 60, 80)
CAMERA_SECONDS = (3, 4, 5, 6)


def _layers(rng: random.Random, edges: dict, target: str) -> tuple | None:
    """(relation, edge, front, middle) for the target: a list edge that holds an element when one does, and the first
    single edge, in random order, whose element is not on the front layer; None when no single edge fits."""
    relations = list(FRONT_RELATIONS)
    rng.shuffle(relations)
    relation = next((rel for rel in relations if edges[target][rel]), relations[0])
    front = sorted({target, *edges[target][relation]})
    for edge in rng.sample(MIDDLE_EDGES, len(MIDDLE_EDGES)):
        nid = edges[target][edge]
        if nid is not None and nid not in front:
            return relation, edge, front, [nid]
    return None


def add_scene(rng: random.Random, row: dict) -> dict | None:
    """The row with a parallax-scene clause after its edit, or None when no single edge of the target holds an element
    off the front layer, or the calls would not fit the episode. The budget is the reference solution's calls plus one;
    over a broken chain it counts the target's inspect, so it does not reveal the break, and the expected scene is
    empty."""
    design, target = json.loads(row["design"]), row["target"]
    relation, edge, scene = rng.choice(FRONT_RELATIONS), rng.choice(MIDDLE_EDGES), {}
    camera = {"move": rng.choice(CAMERA_MOVES), "px": rng.choice(CAMERA_PX), "duration": rng.choice(CAMERA_SECONDS)}
    if target is not None:
        layers = _layers(rng, design["edges"], target)
        if layers is None:
            return None
        relation, edge, front, middle = layers
        scene = {"front": front, "middle": middle, "camera": camera}
    sentence = (
        f"Then stage a 2.5D parallax shot: put the target and every element in its {relation} edge on the front "
        f"layer, and the element in the target's {edge} edge on the middle layer; every other element stays on the "
        f"back layer. Camera: {camera['move']} {camera['px']} px over {camera['duration']} s."
    )
    out = {**row, "scene_relation": relation, "scene_middle_edge": edge, "expected_scene": json.dumps(scene)}
    min_calls = len(reference_calls(out)) if target is not None else row["min_calls"] + (row["op"] not in NEEDS_TARGET)
    budget = min_calls + 1
    if budget + 1 > MAX_TURNS:
        return None
    old_line, new_line = f"Call budget: {row['budget']} tool calls.", f"Call budget: {budget} tool calls."
    out["prompt"] = f"{row['prompt'].replace(old_line, new_line, 1)}\nScene: {sentence}\n{SCENE_FORMAT}"
    out["min_calls"], out["budget"] = min_calls, budget
    out["answer"] = json.dumps({"edits": expected_edits(row["expected"]), "scene": scene})
    return out


def scene_stats(rows: list[dict]) -> dict:
    """Counts by front relation and middle edge, the front layer's sizes, and the scores of replies that get the edit
    right but the scene wrong: only the target in front, and no middle layer. Both should score well below 1."""

    def reply(row, change):
        scene = json.loads(row["expected_scene"])
        return {"edits": expected_edits(row["expected"]), "scene": {**scene, **change(row)} if scene else {}}

    sizes = [len(json.loads(r["expected_scene"])["front"]) for r in rows if r["answerable"]]
    return {
        "by_relation": {rel: sum(r["scene_relation"] == rel for r in rows) for rel in FRONT_RELATIONS},
        "by_middle_edge": {edge: sum(r["scene_middle_edge"] == edge for r in rows) for edge in MIDDLE_EDGES},
        "by_front_size": {n: sizes.count(n) for n in sorted(set(sizes))},
        "front_target_only": policy_score(rows, lambda r: reply(r, lambda r: {"front": [r["target"]]})),
        "no_middle": policy_score(rows, lambda r: reply(r, lambda r: {"middle": []})),
    }
