"""The design-remix task: the two tools' views of a design graph, their replies, the system prompt, and the grader.

A reply is JSON, {"edits": [{"id": ..., "set": {attribute: value}}]}, plus "animations" or "scene" on a row that asks
for one. It scores 1 when it gives exactly the expected design (and animation or scene), and 0 over the call budget.
"""

import json

from halo.environments.tasks.design.animation import parse_spec, specs_match
from halo.environments.tasks.design.design_graph import EDITABLE, NUMERIC, hex_color
from halo.environments.tasks.design.scene import parse_scene, scenes_match

SYSTEM_PROMPT = (
    "You edit a graphic design you cannot see. The design is a set of elements (texts, images and shapes) on a "
    "canvas. Use the tools to read it: find(text) returns the IDs of the text elements whose text contains the "
    "given text, and inspect(id) returns one element's attributes and its edges. The edges name the nearest element "
    "directly above, below, left and right of it (on that side and overlapping it on the other axis), its "
    "container (the smallest element whose box holds it), and lists of the other elements with the same colour "
    "(same_color) and the same font family (same_font). A null edge means there is no such element. Positions are "
    "in pixels from the canvas's top-left corner; left and top are an element's top-left corner. Every tool call "
    "counts against the instruction's call budget, and going over it fails the instruction.\n\n"
    "An instruction names its target by a start text and a chain of steps: find the start text, then follow one "
    "edge per step. If a step has no element, the target does not exist: make no edit.\n\n"
    'Reply with only JSON: {"edits": [{"id": "<element ID>", "set": {"<attribute>": <value>}}]}. '
    "Editable attributes: text, color (#rrggbb), font_family, font_size, font_weight, left, top (numbers in "
    'pixels). Set only what the instruction changes. Reply {"edits": []} when the target does not exist.'
)

BUDGET_EXHAUSTED = "Call budget exhausted: no more tool calls are allowed for this instruction."
MAX_TURNS = 12  # an episode's model turns: the row's calls, at most its budget, then the answer
TEXT_LIMIT = 200  # characters of an element's text a tool shows


def as_json(value):
    return json.loads(value) if isinstance(value, str) else value


# -- tools -----------------------------------------------------------------------------------------------------------


def text_matches(design: dict, query) -> list[dict]:
    q = str(query or "").strip().casefold()
    if not q:
        return []
    hits = []
    for nid, node in sorted(design["nodes"].items()):
        if node["kind"] == "text" and q in node["text"].casefold():
            hits.append({"id": nid, "text": node["text"][:TEXT_LIMIT]})
    return hits


def element_view(design: dict, nid) -> dict | None:
    node = design["nodes"].get(str(nid))
    if node is None:
        return None
    view = {"id": str(nid)}
    for key in (
        "kind",
        "role",
        "text",
        "left",
        "top",
        "width",
        "height",
        "color",
        "font_family",
        "font_size",
        "font_weight",
    ):
        value = node.get(key)
        if value is not None:
            view[key] = value[:TEXT_LIMIT] if key == "text" else value
    view["edges"] = design["edges"][str(nid)]
    return view


def reply_to_find(design: dict, text) -> str:
    """The text the ``find`` tool returns."""
    hits = text_matches(design, text)
    return json.dumps(hits) if hits else f"No text element contains {text!r}."


def reply_to_inspect(design: dict, nid) -> str:
    """The text the ``inspect`` tool returns."""
    view = element_view(design, nid)
    return json.dumps(view) if view else f"No element with ID {nid!r}."


def reply_to_call(design: dict, name: str, arguments: dict) -> str:
    """The reply of one call, budget aside."""
    return reply_to_find(design, arguments["text"]) if name == "find" else reply_to_inspect(design, arguments["id"])


# -- grading ---------------------------------------------------------------------------------------------------------


def parse_claim(response):
    """The outermost JSON object in the reply, tolerating surrounding prose or a code fence."""
    if not isinstance(response, str):
        return None
    start, end = response.find("{"), response.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        claim = json.loads(response[start : end + 1])
    except ValueError:
        return None
    return claim if isinstance(claim, dict) else None


def _norm(attr, value):
    """A comparable form of one attribute value, or raise ValueError."""
    if attr in NUMERIC:
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            raise ValueError(attr)
        number = float(str(value).strip().removesuffix("px"))
        return number
    if attr == "color":
        color = hex_color(value)
        if color is None:
            raise ValueError(attr)
        return color
    if not isinstance(value, str):
        raise ValueError(attr)
    return value.strip().casefold() if attr == "font_family" else value.strip()


def _same(attr, a, b) -> bool:
    if a is None or b is None:
        return a is b
    if attr in NUMERIC:
        return abs(a - b) <= (0 if attr == "font_weight" else 1)
    return a == b


def initial_state(design: dict) -> dict:
    state = {}
    for nid, node in design["nodes"].items():
        state[nid] = {a: (None if node.get(a) is None else _norm(a, node[a])) for a in EDITABLE}
    return state


def state_after(state: dict, edits) -> dict:
    """A new state with edits applied. Raises ValueError for a malformed edit, an unknown element or attribute, or
    a text attribute set on a non-text element."""
    if not isinstance(edits, list):
        raise ValueError("edits must be a list")
    new = {nid: dict(attrs) for nid, attrs in state.items()}
    for edit in edits:
        if not isinstance(edit, dict) or not isinstance(edit.get("set"), dict) or str(edit.get("id")) not in new:
            raise ValueError("bad edit")
        for attr, value in edit["set"].items():
            if attr not in EDITABLE:
                raise ValueError(f"unknown attribute {attr}")
            new[str(edit["id"])][attr] = _norm(attr, value)
    return new


def states_equal(a: dict, b: dict) -> bool:
    return all(_same(attr, a[nid][attr], b[nid][attr]) for nid in a for attr in EDITABLE)


def expected_edits(expected) -> list[dict]:
    return [{"id": nid, "set": changes} for nid, changes in sorted(as_json(expected).items())]


def grade(
    response,
    calls: int,
    design: dict,
    expected,
    budget: int | None = None,
    expected_animations=None,
    expected_scene=None,
) -> dict:
    """Reward and diagnostics for one episode.

    ``expected_animations`` is None for a row that asks for no animation: the reply's ``animations`` key is then
    ignored, so those rows grade as they always have. Otherwise it is the expected spec (``[]`` over a broken chain),
    and the reply's ``animations`` (missing means ``[]``) has to play the same (``animation.specs_match``).
    ``expected_scene`` works the same way for the reply's ``scene`` (``{}`` over a broken chain, missing means
    ``{}``), compared by ``scene.scenes_match``."""
    expected = as_json(expected)
    claim = parse_claim(response)
    edits = claim.get("edits") if claim is not None else None
    over_budget = budget is not None and calls > budget
    answerable = bool(expected)
    valid, final = False, None
    start = initial_state(design)
    if claim is not None and edits is not None:
        try:
            final = state_after(start, edits)
            valid = True
        except (ValueError, TypeError):
            final = None
    target = state_after(start, expected_edits(expected))
    edits_correct = valid and states_equal(final, target)
    animated = expected_animations is not None
    animation_valid = animation_correct = True
    if animated:
        want = parse_spec(as_json(expected_animations), design["nodes"].keys())
        try:
            got = parse_spec(claim.get("animations", []), design["nodes"].keys()) if claim is not None else None
        except (ValueError, TypeError):
            got = None
        animation_valid = got is not None
        animation_correct = animation_valid and specs_match(got, want)
    staged = expected_scene is not None
    scene_valid = scene_correct = True
    if staged:
        want_scene = parse_scene(as_json(expected_scene), design["nodes"].keys())
        try:
            got_scene = parse_scene(claim.get("scene"), design["nodes"].keys()) if claim is not None else None
        except (ValueError, TypeError):
            got_scene = None
        scene_valid = got_scene is not None
        scene_correct = scene_valid and scenes_match(got_scene, want_scene)
    correct = edits_correct and animation_correct and scene_correct
    touched = {str(e.get("id")) for e in edits if isinstance(e, dict)} if isinstance(edits, list) else set()
    return {
        "reward": float(correct and not over_budget),
        "answerable": answerable,
        "abstained": isinstance(edits, list) and not edits,
        "over_budget": over_budget,
        "parsed": claim is not None,
        "valid": valid,
        "right_targets": touched == set(expected),
        "animated": animated,
        "edits_correct": edits_correct,
        "animation_valid": animation_valid,
        "animation_correct": animation_correct,
        "staged": staged,
        "scene_valid": scene_valid,
        "scene_correct": scene_correct,
    }
