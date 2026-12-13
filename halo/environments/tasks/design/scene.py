"""The 2.5D parallax scene a design-remix reply stages after its edit: the elements lifted to the front and middle
layers (every other element stays on the back layer) and one camera move across them. Parsing and comparison only.
"""

CAMERA_MOVES = ("dolly_left", "dolly_right", "crane_up", "crane_down", "push_in")
LAYERS = ("front", "middle")
MAX_PX, MAX_SECONDS = 500.0, 20.0  # a camera travel or duration past these is not a shot
PX_TOLERANCE, SECONDS_TOLERANCE = 1.0, 0.05
SCENE_FORMAT = (
    'Reply with {"edits": [...], "scene": {"front": [IDs], "middle": [IDs], "camera": {"move": "<move>", "px": '
    '<number>, "duration": <seconds>}}}. Every element not listed stays on the back layer. If the target does not '
    "exist, reply with no edits and no scene."
)


def _number(value, unit: str, limit: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(f"{unit} must be a number")
    number = float(str(value).strip().removesuffix(unit))
    if not 0 < number <= limit:
        raise ValueError(f"{number} {unit} is outside (0, {limit}]")
    return number


def parse_scene(scene, element_ids) -> dict:
    """The scene as {"front": frozenset, "middle": frozenset, "camera": {"move", "px", "duration"}}, or {} when the
    reply stages none (None or {}). Raises ValueError for any other shape: a key besides front, middle and camera, a
    layer that is not a list of known element IDs, an ID on both layers, a camera move outside CAMERA_MOVES, or a
    travel or duration out of range. Numbers may carry their unit ("40px", "4s")."""
    if scene is None or scene == {}:
        return {}
    if not isinstance(scene, dict) or set(scene) != {*LAYERS, "camera"}:
        raise ValueError("a scene has exactly front, middle and camera")
    layers = {}
    for name in LAYERS:
        ids = scene[name]
        if not isinstance(ids, list) or not all(isinstance(nid, str) and nid in element_ids for nid in ids):
            raise ValueError(f"{name} must list element IDs of the design")
        layers[name] = frozenset(ids)
    if layers["front"] & layers["middle"]:
        raise ValueError("an element is on two layers")
    camera = scene["camera"]
    if not isinstance(camera, dict) or set(camera) != {"move", "px", "duration"}:
        raise ValueError("camera has exactly move, px and duration")
    if camera["move"] not in CAMERA_MOVES:
        raise ValueError(f"unknown camera move {camera['move']!r}")
    px, duration = _number(camera["px"], "px", MAX_PX), _number(camera["duration"], "s", MAX_SECONDS)
    return {**layers, "camera": {"move": camera["move"], "px": px, "duration": duration}}


def scenes_match(got: dict, want: dict) -> bool:
    """Whether two parsed scenes stage the same shot: the same layers and move, the travel within PX_TOLERANCE and
    the duration within SECONDS_TOLERANCE."""
    if not got or not want:
        return got == want
    a, b = got["camera"], want["camera"]
    return (
        all(got[name] == want[name] for name in LAYERS)
        and a["move"] == b["move"]
        and abs(a["px"] - b["px"]) <= PX_TOLERANCE
        and abs(a["duration"] - b["duration"]) <= SECONDS_TOLERANCE
    )
