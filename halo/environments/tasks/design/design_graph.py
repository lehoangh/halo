"""A design as a graph: its elements (texts, images, shapes) are the nodes, and their spatial and style relations are
the edges. The loaders turn a LICA layout or a GenPoster record into nodes, and ``build_edges`` derives the edges."""

from __future__ import annotations

import re

EDITABLE = ("text", "color", "font_family", "font_size", "font_weight", "left", "top")
NUMERIC = {"font_size", "font_weight", "left", "top"}
DIRECTIONS = ("above", "below", "left", "right")
SINGLE = DIRECTIONS + ("container",)
MULTI = ("same_color", "same_font")
MIN_SIDE = 4  # px; smaller elements are decoration, not nodes


# -- value normalisation ---------------------------------------------------------------------------------------------


def px(value) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    m = re.match(r"\s*(-?[0-9.]+(?:e-?\d+)?)\s*(px)?\s*$", str(value))
    return float(m.group(1)) if m else None


def hex_color(value) -> str | None:
    """A colour as lowercase #rrggbb. Accepts #rgb, #rrggbb, rgb()/rgba() strings and [r, g, b(, a)] lists of 0-1
    floats or 0-255 ints. Anything else, including a fully transparent colour, is None."""
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        if len(value) < 3:
            return None
        if len(value) > 3 and float(value[3]) == 0:
            return None
        scale = 255 if all(float(v) <= 1 for v in value[:3]) else 1
        return "#" + "".join(f"{max(0, min(255, round(float(v) * scale))):02x}" for v in value[:3])
    s = str(value).strip().lower()
    m = re.fullmatch(r"#([0-9a-f]{3}|[0-9a-f]{6})", s)
    if m:
        h = m.group(1)
        return "#" + ("".join(c * 2 for c in h) if len(h) == 3 else h)
    m = re.fullmatch(r"rgba?\(\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*(?:,\s*([0-9.]+)\s*)?\)", s)
    if m:
        if m.group(4) is not None and float(m.group(4)) == 0:
            return None
        return "#" + "".join(f"{max(0, min(255, round(float(m.group(i))))):02x}" for i in (1, 2, 3))
    return None


def split_family(family: str) -> tuple[str, int | None]:
    """LICA's "Name--700" or "Name--700--italic" as (name, weight)."""
    parts = str(family).split("--")
    weight = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else None
    return parts[0].strip(), weight


_PS_WEIGHTS = {
    "thin": 100,
    "hairline": 100,
    "extralight": 200,
    "ultralight": 200,
    "light": 300,
    "regular": 400,
    "book": 400,
    "normal": 400,
    "roman": 400,
    "medium": 500,
    "semibold": 600,
    "demibold": 600,
    "bold": 700,
    "extrabold": 800,
    "ultrabold": 800,
    "heavy": 800,
    "black": 900,
}


def postscript_family(name: str) -> tuple[str, int]:
    """A PostScript font name such as "MontserratAlternates-SemiBold" as ("Montserrat Alternates", 600)."""
    base, _, style = str(name).partition("-")
    family = re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", base).strip() or str(name)
    style_key = re.sub(r"(italic|oblique|it)$", "", style.lower()) or "regular"
    return family, _PS_WEIGHTS.get(style_key, 400)


# -- loaders ---------------------------------------------------------------------------------------------------------


def _rotation(transform) -> float:
    m = re.search(r"rotate\((-?[0-9.]+)deg\)", str(transform or ""))
    return float(m.group(1)) if m else 0.0


def lica_dom_id(comp: dict, index: int) -> str:
    """The element ID html_remix/lica_to_html.py gives a top-level component (index counts from 0)."""
    raw = comp.get("id")
    return "e" + (re.sub(r"[^0-9A-Za-z]+", "_", str(raw)) if raw is not None else f"x{index + 1}")


def build_lica_design(layout: dict) -> dict:
    """{"width", "height", "nodes": {dom_id: node}} from a flat LICA layout. Rotated elements (other than by a
    multiple of 180 degrees), videos and elements without a usable box are left out."""
    width, height = round(px(layout.get("width")) or 0), round(px(layout.get("height")) or 0)
    nodes: dict[str, dict] = {}
    for i, comp in enumerate(layout.get("components") or []):
        ctype = comp.get("type")
        if ctype in ("TEXT", "TEXT_NEW"):
            kind = "text"
        elif ctype == "IMAGE":
            if str(comp.get("src", "")).lower().split("?")[0].endswith((".mp4", ".webm", ".mov")):
                continue
            kind = "image"
        elif ctype == "GROUP" and "path(" in str(comp.get("clipPath", "")) and not comp.get("components"):
            kind = "shape"
        else:
            continue
        if _rotation(comp.get("transform")) % 180:
            continue
        left, top, w, h = (px(comp.get(k)) for k in ("left", "top", "width", "height"))
        if w is None or h is None:
            continue
        left, top = left or 0.0, top or 0.0
        if w < 0:
            left, w = left + w, -w
        if h < 0:
            top, h = top + h, -h
        if w < MIN_SIDE or h < MIN_SIDE or left >= width or top >= height or left + w <= 0 or top + h <= 0:
            continue
        node = {
            "kind": kind,
            "role": None,
            "text": None,
            "left": round(left),
            "top": round(top),
            "width": round(w),
            "height": round(h),
            "color": None,
            "font_family": None,
            "font_size": None,
            "font_weight": None,
        }
        if kind == "text":
            text = str(comp.get("text") or "").strip()
            if not text:
                continue
            family, weight = split_family(comp.get("fontFamily") or "")
            size = px(comp.get("fontSize"))
            node.update(
                text=text,
                color=hex_color(comp.get("color")),
                font_family=family or None,
                font_size=round(size) if size else None,
                font_weight=weight or (int(comp["fontWeight"]) if str(comp.get("fontWeight", "")).isdigit() else None),
            )
        elif kind == "shape":
            node["color"] = hex_color(comp.get("background")) or hex_color(comp.get("backgroundColor"))
        nodes[lica_dom_id(comp, i)] = node
    return {"width": width, "height": height, "nodes": nodes}


GENPOSTER_ROLES = {
    "Bodytext": "body text",
    "Calls to Action": "call to action",
    "Date": "date",
    "Detailed items": "detail",
    "Location": "location",
    "Menu Items": "menu item",
    "Name": "name",
    "Others": None,
    "Phone number": "phone number",
    "Social Media": "social media",
    "Subtitle": "subtitle",
    "Title": "title",
    "Website": "website",
}


def build_genposter_design(meta: dict) -> dict:
    """{"width", "height", "nodes"} from a genposter_sample.py record: one text node per text layer, in PSD pixels.
    The background art is one image in the HTML but not a node."""
    layers = meta.get("layers") or []
    size = next((layer.get("psd_size") for layer in layers if layer.get("psd_size")), None) or meta.get("image_size")
    width, height = int(size[0]), int(size[1])
    nodes: dict[str, dict] = {}
    for i, layer in enumerate(layers):
        text = str(layer.get("text") or "").strip()
        box = layer.get("bbox")
        if not text or not box or (layer.get("angle") or 0) % 180:
            continue
        x1, y1, x2, y2 = (float(v) for v in box)
        if x2 - x1 < MIN_SIDE or y2 - y1 < MIN_SIDE:
            continue
        family, weight = postscript_family(layer.get("font") or "")
        size_px = layer.get("font_size")
        nodes[f"t{i}"] = {
            "kind": "text",
            "role": GENPOSTER_ROLES.get(layer.get("label")),
            "text": text,
            "left": round(x1),
            "top": round(y1),
            "width": round(x2 - x1),
            "height": round(y2 - y1),
            "color": hex_color(layer.get("fill_color")),
            "font_family": family,
            "font_size": round(float(size_px)) if size_px else None,
            "font_weight": weight,
        }
    return {"width": width, "height": height, "nodes": nodes}


# -- edges -----------------------------------------------------------------------------------------------------------


def _span(a, b, lo, size):
    """Overlap length of a and b on one axis."""
    return min(a[lo] + a[size], b[lo] + b[size]) - max(a[lo], b[lo])


def _holds(outer: dict, inner: dict, tol: int = 1) -> bool:
    return (
        outer["left"] - tol <= inner["left"]
        and outer["top"] - tol <= inner["top"]
        and inner["left"] + inner["width"] <= outer["left"] + outer["width"] + tol
        and inner["top"] + inner["height"] <= outer["top"] + outer["height"] + tol
    )


def _area(n: dict) -> int:
    return n["width"] * n["height"]


def build_edges(nodes: dict[str, dict]) -> dict[str, dict]:
    """{node_id: {relation: target}} for nodes of the form {kind, role, text, left, top, width, height, color,
    font_family, font_size, font_weight}. ``above``/``below``/``left``/``right`` name the nearest element on that side
    whose box overlaps on the other axis and ``container`` the smallest box holding it (an ID or None); ``same_color``
    and ``same_font`` list every other element sharing the colour or font family."""
    edges: dict[str, dict] = {}
    ids = sorted(nodes)
    for a_id in ids:
        a = nodes[a_id]
        out: dict = {}
        for rel in DIRECTIONS:
            best = None
            for b_id in ids:
                if b_id == a_id:
                    continue
                b = nodes[b_id]
                if _holds(b, a) or _holds(a, b):
                    continue  # a container is not beside what it holds
                if rel in ("above", "below"):
                    overlap = _span(a, b, "left", "width")
                    gap = (
                        b["top"] - (a["top"] + a["height"]) if rel == "below" else a["top"] - (b["top"] + b["height"])
                    )
                    slack = 0.25 * min(a["height"], b["height"])
                else:
                    overlap = _span(a, b, "top", "height")
                    gap = (
                        b["left"] - (a["left"] + a["width"])
                        if rel == "right"
                        else a["left"] - (b["left"] + b["width"])
                    )
                    slack = 0.25 * min(a["width"], b["width"])
                if overlap <= 0 or gap < -slack:
                    continue
                key = (gap, -overlap, b_id)
                if best is None or key < best[0]:
                    best = (key, b_id)
            out[rel] = best[1] if best else None
        holders = [b_id for b_id in ids if b_id != a_id and _area(nodes[b_id]) > _area(a) and _holds(nodes[b_id], a)]
        out["container"] = min(holders, key=lambda b_id: (_area(nodes[b_id]), b_id)) if holders else None
        out["same_color"] = sorted(b for b in ids if b != a_id and a["color"] and nodes[b]["color"] == a["color"])
        out["same_font"] = sorted(
            b for b in ids if b != a_id and a["font_family"] and nodes[b]["font_family"] == a["font_family"]
        )
        edges[a_id] = out
    return edges


def follow(edges: dict[str, dict], start: str, chain: list[str]) -> str | None:
    """The node reached from start along a chain of single-target relations, or None where a step has no target."""
    node = start
    for rel in chain:
        node = edges[node].get(rel)
        if node is None:
            return None
    return node
