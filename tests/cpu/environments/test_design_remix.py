"""Design remix: graph edges from boxes and styles, the grader, generated rows and their reference solutions, the
entrance-animation spec and its rows, group animations, and the two design loaders, each pinned on hand-built
designs."""

import json
import random

import pytest

from halo.environments.tasks.design.animation import EASES, parse_spec, specs_match, value_at
from halo.environments.tasks.design.design_graph import (
    build_edges,
    build_genposter_design,
    build_lica_design,
    follow,
    hex_color,
    postscript_family,
)
from halo.environments.tasks.design.group_animation import GROUP_OPS, ORDERS, add_group_animation
from halo.environments.tasks.design.reference_solutions import reference_calls, reference_reply
from halo.environments.tasks.design.remix_rows import AURA_OPS, EFFECTS, HEADING_PX, OPS, add_animation, build_row
from halo.environments.tasks.design.remix_task import MAX_TURNS, element_view, grade
from halo.environments.tasks.design.scene import SCENE_FORMAT, parse_scene, scenes_match
from halo.environments.tasks.design.scene_rows import FRONT_RELATIONS, add_scene


def node(left, top, width, height, kind="text", text="x", color="#000000", family="Inter", size=20):
    return {
        "kind": kind,
        "role": None,
        "text": text if kind == "text" else None,
        "left": left,
        "top": top,
        "width": width,
        "height": height,
        "color": color,
        "font_family": family if kind == "text" else None,
        "font_size": size if kind == "text" else None,
        "font_weight": 400 if kind == "text" else None,
    }


# A card (shape) holding a title and a button; a caption sits under the card, a logo to the right of the title.
NODES = {
    "card": node(0, 0, 400, 300, kind="shape", color="#ffeecc"),
    "title": node(20, 20, 200, 40, text="SUMMER SALE", color="#112233"),
    "button": node(20, 200, 120, 40, text="Shop now", color="#112233", size=16),
    "logo": node(250, 25, 60, 30, kind="image"),
    "caption": node(20, 320, 300, 20, text="Terms apply", color="#999999", size=12),
}
DESIGN = {"width": 500, "height": 400, "nodes": NODES, "edges": build_edges(NODES)}


def test_colors_and_fonts():
    assert hex_color("rgb(1, 2, 255)") == "#0102ff"
    assert hex_color([1.0, 0.0, 0.5, 1.0]) == "#ff0080"
    assert hex_color("#ABC") == "#aabbcc"
    assert hex_color("rgba(0,0,0,0)") is None
    assert postscript_family("MontserratAlternates-SemiBold") == ("Montserrat Alternates", 600)
    assert postscript_family("PTSans-Regular") == ("PT Sans", 400)


def test_edges():
    e = DESIGN["edges"]
    assert e["title"]["below"] == "button" and e["button"]["above"] == "title"
    assert e["title"]["right"] == "logo" and e["logo"]["left"] == "title"
    assert e["title"]["container"] == "card" and e["caption"]["container"] is None
    assert e["button"]["below"] == "caption"  # the card holds the button, so it is not below it
    assert e["card"]["below"] == "caption" and e["card"]["right"] is None  # its contents are not beside it
    assert e["title"]["same_color"] == ["button"] and "caption" in e["title"]["same_font"]
    assert follow(e, "logo", ["left", "below"]) == "button"
    assert follow(e, "caption", ["below"]) is None


def test_grade():
    expected = json.dumps({"button": {"color": "#ff0000"}})
    ok = json.dumps({"edits": [{"id": "button", "set": {"color": "rgb(255, 0, 0)"}}]})
    assert grade(ok, 3, DESIGN, expected, 4)["reward"] == 1.0
    assert grade(ok, 5, DESIGN, expected, 4)["reward"] == 0.0  # over budget
    extra = json.dumps({"edits": [{"id": "button", "set": {"color": "#ff0000"}}, {"id": "title", "set": {"top": 1}}]})
    assert grade(extra, 3, DESIGN, expected, 4)["reward"] == 0.0  # changed something else
    assert (
        grade(json.dumps({"edits": [{"id": "nope", "set": {"color": "#ff0000"}}]}), 1, DESIGN, expected)["valid"]
        is False
    )
    move = json.dumps({"title": {"left": 150}})
    assert grade(json.dumps({"edits": [{"id": "title", "set": {"left": "151px"}}]}), 1, DESIGN, move)["reward"] == 1.0
    assert grade(json.dumps({"edits": []}), 1, DESIGN, "{}")["reward"] == 1.0  # broken chain: no edit is right
    assert grade("no json here", 1, DESIGN, "{}")["reward"] == 0.0
    assert "edges" in element_view(DESIGN, "title") and element_view(DESIGN, "zz") is None


def tween(nid="title", prop="opacity", a=0, b=1, duration=0.8, delay=0.2, ease="power2.out"):
    return {"id": nid, "property": prop, "from": a, "to": b, "duration": duration, "delay": delay, "ease": ease}


def test_eases_follow_gsap():
    # GSAP 3.15.1 values (competition/check_animation_gsap.py compares every ease with GSAP itself).
    assert EASES["power2.out"](0.5) == pytest.approx(0.875)
    assert EASES["power1.inOut"](0.25) == pytest.approx(0.125)
    assert EASES["power2"](0.3) == EASES["power2.out"](0.3)  # a bare name is the out ease
    assert EASES["back.out"](0.6) > 1  # back overshoots
    for ease in EASES.values():
        assert ease(0) == pytest.approx(0, abs=1e-12) and ease(1) == pytest.approx(1)
    one = parse_spec([tween()], {"title"})[0]
    assert value_at(one, 0) == 0 and value_at(one, 0.2) == 0  # a fromTo holds its from value before its start
    assert value_at(one, 0.6) == pytest.approx(0.875) and value_at(one, 5) == 1


def test_spec_is_refused_when_malformed():
    ids = {"title", "button"}
    assert parse_spec([{k: v for k, v in tween().items() if k not in ("delay", "ease")}], ids)[0]["ease"] == (
        "power1.out"
    )  # GSAP's default ease
    for bad in (
        [tween(nid="nope")],
        [tween(prop="color")],
        [tween(ease="wobble")],
        [tween(duration=0)],
        [tween(a=2)],  # opacity above 1
        [tween(a=True)],
        [tween(), tween(a=0.5)],  # two tweens on one pair
        [{**tween(), "stagger": 0.1}],
        {"id": "title"},
    ):
        with pytest.raises(ValueError):
            parse_spec(bad, ids)


def test_specs_match_by_how_they_play():
    ids = {"title", "button"}
    a = parse_spec([tween(), tween("button", "y", 40, 0)], ids)
    assert specs_match(a, parse_spec([tween("button", "y", 40, 0, ease="power2"), tween()], ids))
    assert not specs_match(a, parse_spec([tween(), tween("button", "y", 40, 0, delay=0.5)], ids))
    assert not specs_match(a, parse_spec([tween(), tween("button", "y", 40, 0, ease="back.out")], ids))
    assert not specs_match(a, parse_spec([tween()], ids))  # a pair left out


def test_grade_with_animations():
    expected = json.dumps({"button": {"color": "#ff0000"}})
    edits = [{"id": "button", "set": {"color": "#ff0000"}}]
    want = json.dumps([tween("button")])
    both = json.dumps({"edits": edits, "animations": [tween("button", ease="power2")]})
    assert grade(both, 3, DESIGN, expected, 4, want)["reward"] == 1.0
    g = grade(json.dumps({"edits": edits}), 3, DESIGN, expected, 4, want)
    assert g["reward"] == 0.0 and g["edits_correct"] and g["animation_valid"] and not g["animation_correct"]
    g = grade(json.dumps({"edits": edits, "animations": [tween("zz")]}), 3, DESIGN, expected, 4, want)
    assert g["reward"] == 0.0 and not g["animation_valid"]
    # A row with no animation clause ignores the key, so the plain rows grade as they always have.
    assert grade(json.dumps({"edits": edits, "animations": "junk"}), 3, DESIGN, expected, 4)["reward"] == 1.0
    # A broken chain wants no edit and no animation.
    assert grade(json.dumps({"edits": [], "animations": []}), 1, DESIGN, "{}", 4, "[]")["reward"] == 1.0
    assert grade(json.dumps({"edits": [], "animations": [tween()]}), 1, DESIGN, "{}", 4, "[]")["reward"] == 0.0


CAMERA = {"move": "dolly_left", "px": 40, "duration": 4}


def scene(front, middle, **camera):
    return {"front": front, "middle": middle, "camera": {**CAMERA, **camera}}


def test_scene_spec_is_refused_when_malformed():
    ids = set(NODES)
    parsed = parse_scene(scene(["title"], [], px="40px"), ids)
    assert parsed["camera"]["px"] == 40.0 and parsed["front"] == frozenset({"title"}) and parsed["middle"] == set()
    assert parse_scene(scene(["title"], [], px=40.0, duration="4s"), ids)["camera"]["duration"] == 4.0
    assert parse_scene(None, ids) == {} and parse_scene({}, ids) == {}
    for bad in (
        scene(["title"], ["title"]),  # one element on two layers
        {**scene(["title"], []), "back": ["card"]},
        scene(["title"], [], move="zoom"),
        scene(["title"], [], px=0),
        scene(["title"], [], px=True),
        scene(["title"], [], duration=30),
        scene(["nope"], []),
        scene("title", []),
        {"front": ["title"], "middle": []},  # no camera
        ["title"],
    ):
        with pytest.raises(ValueError):
            parse_scene(bad, ids)


def test_scenes_match():
    ids = set(NODES)
    want = parse_scene(scene(["title", "button"], ["card"]), ids)
    assert scenes_match(parse_scene(scene(["button", "title"], ["card"], px=40.6), ids), want)
    assert not scenes_match(parse_scene(scene(["button", "title"], ["card"], px=42), ids), want)
    assert not scenes_match(parse_scene(scene(["button", "title"], []), ids), want)  # the middle element left out
    assert not scenes_match(parse_scene(scene(["button", "title"], ["card"], move="dolly_right"), ids), want)
    assert not scenes_match(parse_scene(scene(["button", "title"], ["card"], duration=4.1), ids), want)
    assert scenes_match({}, {}) and not scenes_match({}, want) and not scenes_match(want, {})


def test_grade_with_scene():
    expected = json.dumps({"button": {"color": "#ff0000"}})
    edits = [{"id": "button", "set": {"color": "#ff0000"}}]
    want = json.dumps(scene(["title", "button"], ["card"]))

    def graded(reply, calls=3, expected=expected, want=want):
        return grade(json.dumps(reply), calls, DESIGN, expected, 4, expected_scene=want)

    g = graded({"edits": edits, "scene": scene(["button", "title"], ["card"], px="40px")})
    assert g["reward"] == 1.0 and g["staged"] and g["scene_correct"]
    g = graded({"edits": edits, "scene": scene(["title"], ["card"])})
    assert g["reward"] == 0.0 and g["edits_correct"] and g["scene_valid"] and not g["scene_correct"]
    g = graded({"edits": edits})
    assert g["reward"] == 0.0 and g["scene_valid"] and not g["scene_correct"]
    g = graded({"edits": edits, "scene": scene(["title"], ["title"])})
    assert g["reward"] == 0.0 and not g["scene_valid"]
    # A row that asks for no scene ignores the key, so the other rows grade as they always have.
    g = grade(json.dumps({"edits": edits, "scene": "junk"}), 3, DESIGN, expected, 4)
    assert g["reward"] == 1.0 and not g["staged"]
    # A broken chain wants no edit and no scene.
    assert graded({"edits": []}, 1, "{}", "{}")["reward"] == 1.0
    assert graded({"edits": [], "scene": {}}, 1, "{}", "{}")["reward"] == 1.0
    assert graded({"edits": [], "scene": scene(["title"], [])}, 1, "{}", "{}")["reward"] == 0.0


def test_animated_rows_and_oracle():
    design = {"source": "test", "design_id": "d0", **DESIGN}
    rng = random.Random(0)
    made = swaps = 0
    for i in range(400):
        op = ("recolor", "retext", "swap_text", "scale_font", "center")[i % 5]
        row = build_row(rng, design, op, 1 + i % 2, i % 7 == 0, f"t{i}")
        if row is None:
            continue
        animated = add_animation(rng, row)
        made += 1
        calls = reference_calls(animated)
        assert calls == reference_calls(row) and animated["budget"] == row["budget"]  # the clause costs no call
        view, spec = json.loads(animated["design"]), json.loads(animated["expected_animations"])
        args = (len(calls), view, animated["expected"], animated["budget"], animated["expected_animations"])
        assert grade(reference_reply(animated), *args)["reward"] == 1.0
        assert grade(reference_reply(row), *args)["reward"] == float(not row["answerable"])
        assert row["prompt"] in animated["prompt"] and animated["effect"] in animated["prompt"]
        if not row["answerable"]:
            assert spec == []
            continue
        targets = {tw["id"] for tw in spec}
        assert targets == ({row["target"], row["other"]} if op == "swap_text" else {row["target"]})
        assert len(spec) == len(targets) * len(EFFECTS[animated["effect"]])
        swaps += op == "swap_text"
    assert made > 100 and swaps > 10


def test_rows_and_oracle():
    design = {"source": "test", "design_id": "d0", **DESIGN}
    rng = random.Random(0)
    made = 0
    for i in range(400):
        op = (
            "recolor",
            "retext",
            "copy_style",
            "align_left",
            "place_below",
            "center",
            "scale_font",
            "recolor_group",
            "swap_text",
        )[i % 9]
        row = build_row(rng, design, op, 1 + i % 2, i % 7 == 0, f"t{i}")
        if row is None:
            continue
        made += 1
        calls = reference_calls(row)
        assert len(calls) <= row["budget"], row["id"]
        assert (
            grade(reference_reply(row), len(calls), json.loads(row["design"]), row["expected"], row["budget"])[
                "reward"
            ]
            == 1.0
        )
        assert row["anchor_quote"] in row["prompt"]
        names = set(json.loads(row["design"])["nodes"])
        assert names.isdisjoint(NODES)  # IDs are relabelled per row
    assert made > 100


# A landing-page hero: a display font for two headings and a tagline, a body font for the button and the footnote.
HERO = {
    "hero": node(0, 0, 1440, 900, kind="shape", color="#0b0b0f"),
    "title": node(200, 200, 800, 80, text="Design at the speed of thought", color="#ffffff", family="Geist", size=64),
    "kicker": node(200, 140, 300, 30, text="New in Aura", color="#ffffff", family="Geist", size=24),
    "tagline": node(200, 300, 600, 24, text="Remix any template", color="#aaaaaa", family="Geist", size=18),
    "button": node(200, 380, 160, 44, text="Start building", color="#0b0b0f", family="Inter", size=16),
    "note": node(200, 460, 300, 20, text="No card required", color="#aaaaaa", family="Inter", size=14),
}


def test_aura_rows():
    design = {"source": "test", "design_id": "hero", "width": 1440, "height": 900, "nodes": HERO}
    design["edges"] = build_edges(HERO)
    rng = random.Random(0)
    seen = {}
    for i in range(600):
        op = AURA_OPS[i % len(AURA_OPS)]
        row = build_row(rng, design, op, 1 + i % 2, i % 7 == 0, f"a{i}")
        if row is None:
            continue
        seen[op] = seen.get(op, 0) + 1
        calls = reference_calls(row)
        assert len(calls) <= row["budget"] and row["budget"] + 1 <= MAX_TURNS, row["id"]
        view = json.loads(row["design"])
        assert grade(reference_reply(row), len(calls), view, row["expected"], row["budget"])["reward"] == 1.0
        expected = json.loads(row["expected"])
        if op == "restyle_headings" and expected:
            # Only the display-font texts above 20 px change; the 18 px tagline in the same font does not.
            assert {view["nodes"][n]["text"] for n in expected} == {"Design at the speed of thought", "New in Aura"}
            assert all(view["nodes"][n]["font_size"] > HEADING_PX for n in expected)
            assert row["min_calls"] == 1 + row["hops"] + 1 + 2  # the target, then its two same-font texts
        if op == "refont_group" and expected:
            families = {json.dumps(sorted(v.items())) for v in expected.values()}
            assert len(families) == 1 and len(expected) in (2, 3)  # one new family over a whole font group
    assert seen.get("restyle_headings", 0) > 10 and seen.get("refont_group", 0) > 10


def test_group_animation_rows():
    design = {"source": "test", "design_id": "hero", "width": 1440, "height": 900, "nodes": HERO}
    design["edges"] = build_edges(HERO)
    rng = random.Random(0)
    made, broken, relations = 0, 0, set()
    for i in range(300):
        row = build_row(rng, design, GROUP_OPS[i % len(GROUP_OPS)], 1 + i % 2, i % 7 == 0, f"g{i}")
        animated = add_group_animation(rng, row) if row else None
        if animated is None:
            continue
        made += 1
        calls, view = reference_calls(animated), json.loads(animated["design"])
        spec = json.loads(animated["expected_animations"])
        args = (len(calls), view, animated["expected"], animated["budget"], animated["expected_animations"])
        assert animated["budget"] == animated["min_calls"] + 1 and animated["budget"] + 1 <= MAX_TURNS
        assert f"Call budget: {animated['budget']} tool calls." in animated["prompt"]
        assert grade(reference_reply(animated), *args)["reward"] == 1.0
        if not row["answerable"]:
            broken += 1
            assert spec == []
            continue
        assert len(calls) == animated["min_calls"]
        target, members, relation = row["target"], json.loads(animated["group_members"]), animated["group_relation"]
        relations.add(relation)
        assert set(members) == {target, *view["edges"][target][relation]} and len(members) >= 2
        key = ORDERS[animated["group_order"]][0]
        assert [view["nodes"][m][key] for m in members] == sorted(view["nodes"][m][key] for m in members)
        assert {a["id"] for name, a in calls if name == "inspect"} >= set(members)  # every position is read
        # The same tweens in reverse order, or the target's alone, miss.
        delay = {m: next(tw["delay"] for tw in spec if tw["id"] == m) for m in members}
        flipped = [{**tw, "delay": delay[members[::-1][members.index(tw["id"])]]} for tw in spec]
        alone = [tw for tw in spec if tw["id"] == target]
        for animations in (flipped, alone):
            reply = json.dumps({"edits": json.loads(animated["answer"])["edits"], "animations": animations})
            assert grade(reply, *args)["reward"] == 0.0
    assert made > 100 and broken > 10 and relations == {"same_color", "same_font"}


def test_scene_rows_and_oracle():
    design = {"source": "test", "design_id": "hero", "width": 1440, "height": 900, "nodes": HERO}
    design["edges"] = build_edges(HERO)
    rng = random.Random(0)
    made, broken, relations, middles = 0, 0, set(), set()
    for i in range(300):
        row = build_row(rng, design, OPS[i % len(OPS)], 1 + i % 2, i % 7 == 0, f"s{i}")
        staged = add_scene(rng, row) if row else None
        if staged is None:
            continue
        made += 1
        calls, view, want = reference_calls(staged), json.loads(staged["design"]), json.loads(staged["expected_scene"])
        args = (len(calls), view, staged["expected"], staged["budget"])

        def score(reply_scene, staged=staged, args=args):
            reply = json.dumps({"edits": json.loads(staged["answer"])["edits"], "scene": reply_scene})
            return grade(reply, *args, expected_scene=staged["expected_scene"])["reward"]

        assert staged["budget"] == staged["min_calls"] + 1 and staged["budget"] + 1 <= MAX_TURNS
        assert f"Call budget: {staged['budget']} tool calls." in staged["prompt"]
        assert "\nScene: Then stage a 2.5D parallax shot" in staged["prompt"] and SCENE_FORMAT in staged["prompt"]
        assert grade(reference_reply(staged), *args, expected_scene=staged["expected_scene"])["reward"] == 1.0
        if not row["answerable"]:
            broken += 1
            assert want == {} and len(calls) <= staged["budget"]
            assert score(scene([staged["anchor"]], [])) == 0.0  # a scene over a broken chain misses
            continue
        assert len(calls) == staged["min_calls"]
        target, relation, edge = row["target"], staged["scene_relation"], staged["scene_middle_edge"]
        relations.add(relation)
        middles.add(edge)
        edges = view["edges"][target]
        assert ("inspect", {"id": target}) in calls  # the target's edges name every staged element
        assert want["front"] == sorted({target, *edges[relation]})
        assert want["middle"] == [edges[edge]] and edges[edge] not in want["front"]
        if edges[relation]:
            assert score({**want, "front": [target]}) == 0.0
        assert score({**want, "middle": []}) == 0.0
    assert made > 100 and broken > 10 and relations == set(FRONT_RELATIONS) and len(middles) >= 3


def test_restyle_headings_needs_a_budget_that_fits():
    crowd = {
        f"t{i}": node(10, 30 * i, 100, 20, text=f"line {i}", family="Inter", size=24 + i % 2 * -10) for i in range(12)
    }
    design = {"source": "test", "design_id": "crowd", "width": 200, "height": 400, "nodes": crowd}
    design["edges"] = build_edges(crowd)
    rng = random.Random(0)
    assert all(build_row(rng, design, "restyle_headings", 1, False, f"c{i}") is None for i in range(50))
    assert any(build_row(rng, design, "refont_group", 1, False, f"r{i}") for i in range(50))


def test_loaders():
    layout = {
        "width": "300px",
        "height": "200px",
        "components": [
            {
                "type": "TEXT",
                "text": "Hi",
                "left": "10px",
                "top": "10px",
                "width": "50px",
                "height": "20px",
                "color": "rgb(0, 0, 0)",
                "fontFamily": "Inter--700",
                "fontSize": "18px",
            },
            {"type": "IMAGE", "src": "a.png", "left": "100px", "top": "0px", "width": "-50px", "height": "40px"},
            {
                "type": "TEXT",
                "text": "Tilted",
                "left": "0px",
                "top": "100px",
                "width": "80px",
                "height": "20px",
                "transform": "rotate(30deg)",
            },
        ],
    }
    d = build_lica_design(layout)
    assert (
        list(d["nodes"]) == ["ex1", "ex2"]
        and d["nodes"]["ex2"]["left"] == 50
        and d["nodes"]["ex1"]["font_weight"] == 700
    )
    meta = {
        "image_size": [100, 100],
        "layers": [
            {
                "text": "Title",
                "bbox": [0, 0, 50, 20],
                "psd_size": [200, 100],
                "font": "Lato-Bold",
                "font_size": 30.4,
                "fill_color": [1, 1, 1, 1],
                "label": "Title",
                "angle": 0,
            }
        ],
    }
    g = build_genposter_design(meta)
    assert g["width"] == 200 and g["nodes"]["t0"]["role"] == "title" and g["nodes"]["t0"]["font_size"] == 30


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
