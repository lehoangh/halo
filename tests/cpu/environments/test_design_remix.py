"""Design remix: graph edges from boxes and styles, the grader, generated rows and their reference solutions, and the
two design loaders, each pinned on hand-built designs."""

import json
import random

import pytest

from halo.environments.tasks.design.design_graph import (
    build_edges,
    build_genposter_design,
    build_lica_design,
    follow,
    hex_color,
    postscript_family,
)
from halo.environments.tasks.design.reference_solutions import reference_calls, reference_reply
from halo.environments.tasks.design.remix_rows import build_row
from halo.environments.tasks.design.remix_task import element_view, grade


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
