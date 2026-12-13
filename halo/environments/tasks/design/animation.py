"""Entrance animations for design remix: the JSON spec of GSAP fromTo tweens a reply carries, sampled as GSAP 3.15.1
plays it, and the comparison the grader uses (the design-remix task page has the format).
"""

import json
import math

PROPERTIES = {  # property: (lowest, highest) value a tween may name
    "opacity": (0.0, 1.0),
    "x": (-5000.0, 5000.0),
    "y": (-5000.0, 5000.0),
    "scale": (0.0, 10.0),
    "rotation": (-3600.0, 3600.0),
}
TOLERANCE = {"opacity": 0.02, "x": 1.0, "y": 1.0, "scale": 0.02, "rotation": 1.0}
DEFAULT_EASE = "power1.out"  # gsap.defaults().ease
MAX_SECONDS = 10.0  # a tween's duration and delay
MAX_TWEENS = 16
SAMPLES = 41
KEYS = {"id", "property", "from", "to", "duration", "delay", "ease"}
REQUIRED = {"id", "property", "from", "to", "duration"}


def _power_in(n):
    return lambda p: p**n


def _sine_in(p):
    return 1.0 if p == 1 else 1 - math.cos(p * math.pi / 2)


def _back_out(p, s=1.70158):
    if not p:
        return 0.0
    p -= 1
    return p * p * ((s + 1) * p + s) + 1


def _family(ease_in=None, ease_out=None, in_out=None):
    """GSAP's _insertEase: out mirrors in, inOut joins the two halves, unless given."""
    ease_in = ease_in or (lambda p: 1 - ease_out(1 - p))
    ease_out = ease_out or (lambda p: 1 - ease_in(1 - p))
    in_out = in_out or (lambda p: ease_in(p * 2) / 2 if p < 0.5 else 1 - ease_in((1 - p) * 2) / 2)
    return {"in": ease_in, "out": ease_out, "inOut": in_out}


def _from_out(ease_out):
    """GSAP's _easeInOutFromOut, which Back uses for inOut."""
    return lambda p: (1 - ease_out(1 - p * 2)) / 2 if p < 0.5 else 0.5 + ease_out((p - 0.5) * 2) / 2


def _eases() -> dict:
    eases = {"none": lambda p: p, "linear": lambda p: p}
    families = {f"power{n}": _family(_power_in(n + 1)) for n in range(1, 5)}
    families["sine"] = _family(_sine_in)
    families["back"] = _family(ease_out=_back_out, in_out=_from_out(_back_out))
    for name, family in families.items():
        eases[name] = family["out"]  # GSAP reads a bare name as its out ease
        for kind, fn in family.items():
            eases[f"{name}.{kind}"] = fn
    return eases


EASES = _eases()


def _number(value, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("not a finite number")
    if not low <= value <= high:
        raise ValueError(f"{value} outside [{low}, {high}]")
    return float(value)


def parse_spec(animations, element_ids) -> list[dict]:
    """The spec in canonical form (every key present, the ease named), or raise ValueError: an unknown key, element,
    property or ease, a value out of range, or two tweens on one (element, property) pair."""
    if not isinstance(animations, list) or len(animations) > MAX_TWEENS:
        raise ValueError("animations must be a list of at most 16 tweens")
    tweens, pairs = [], set()
    for tween in animations:
        if not isinstance(tween, dict) or not REQUIRED <= tween.keys() <= KEYS:
            raise ValueError("a tween needs id, property, from, to and duration, and may add delay and ease")
        nid, prop = str(tween["id"]), tween["property"]
        if nid not in element_ids:
            raise ValueError(f"unknown element {nid}")
        if prop not in PROPERTIES:
            raise ValueError(f"unknown property {prop}")
        if (nid, prop) in pairs:
            raise ValueError(f"two tweens on {nid}.{prop}")
        pairs.add((nid, prop))
        ease = tween.get("ease", DEFAULT_EASE)
        if ease not in EASES:
            raise ValueError(f"unknown ease {ease}")
        duration = _number(tween["duration"], 0.0, MAX_SECONDS)
        if duration <= 0:
            raise ValueError("duration must be positive")
        tweens.append(
            {
                "id": nid,
                "property": prop,
                "from": _number(tween["from"], *PROPERTIES[prop]),
                "to": _number(tween["to"], *PROPERTIES[prop]),
                "duration": duration,
                "delay": _number(tween.get("delay", 0), 0.0, MAX_SECONDS),
                "ease": ease,
            }
        )
    return tweens


def value_at(tween: dict, t: float) -> float:
    """The property's value at timeline time t. A fromTo renders its start values at once, so before its delay the
    property holds ``from``; the eases are GSAP's own formulas (src/gsap-core.js)."""
    p = min(max((t - tween["delay"]) / tween["duration"], 0.0), 1.0)
    return tween["from"] + (tween["to"] - tween["from"]) * EASES[tween["ease"]](p)


def end_time(tweens) -> float:
    return max((tw["delay"] + tw["duration"] for tw in tweens), default=0.0)


def specs_match(a: list[dict], b: list[dict]) -> bool:
    """Whether two canonical specs play the same: the same (element, property) pairs, and every pair within
    ``TOLERANCE`` at ``SAMPLES`` evenly spaced times over both timelines. So an ease alias or a reordered list
    matches."""
    by_a = {(tw["id"], tw["property"]): tw for tw in a}
    by_b = {(tw["id"], tw["property"]): tw for tw in b}
    if by_a.keys() != by_b.keys():
        return False
    span = max(end_time(a), end_time(b))
    times = [span * k / (SAMPLES - 1) for k in range(SAMPLES)]
    return all(
        abs(value_at(by_a[pair], t) - value_at(by_b[pair], t)) <= TOLERANCE[pair[1]] for pair in by_a for t in times
    )


def gsap_timeline_js(tweens, selector='[data-id="{id}"]') -> str:
    """The spec as GSAP code on a paused timeline, for rendering a reply in a browser."""
    lines = ["const tl = gsap.timeline({paused: true});"]
    for tw in tweens:
        target = json.dumps(selector.format(id=tw["id"]))
        start = json.dumps({tw["property"]: tw["from"]})
        end = json.dumps({tw["property"]: tw["to"], "duration": tw["duration"], "ease": tw["ease"]})
        lines.append(f"tl.fromTo({target}, {start}, {end}, {tw['delay']});")
    return "\n".join(lines)
