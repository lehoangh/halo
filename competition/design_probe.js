// The elements of a rendered web design's first screen, for design_graph.build_html_design.
// Run as a function expression: Playwright's page.evaluate(source), or `(<source>)()` in a browser console.
// Texts are the blocks that own text (inline children such as <span> and <a> merge into their block), boxed by
// their text's own rectangles; images are <img>, <svg>, <video>, <canvas> and background-image boxes; shapes are
// boxes with a visible background colour. Values are the browser's computed styles, unnormalised.
() => {
  const W = document.documentElement.clientWidth;
  const H = window.innerHeight;
  const SKIP = new Set(["SCRIPT", "STYLE", "NOSCRIPT", "TEMPLATE", "HEAD", "TITLE", "META", "LINK"]);
  const style = (el) => getComputedStyle(el);
  const shown = (el) => {
    let opacity = 1;
    for (let e = el; e && e.nodeType === 1; e = e.parentElement) {
      const s = style(e);
      if (s.display === "none" || s.visibility === "hidden") return false;
      opacity *= parseFloat(s.opacity);
    }
    return opacity >= 0.5;
  };
  const inline = (el) => style(el).display === "inline";
  const ownText = (el) =>
    [...el.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim());
  const blockOf = (el) => {
    let b = el;
    while (inline(b) && b.parentElement && b.parentElement !== document.body) {
      const p = b.parentElement;
      if (!ownText(p) && !inline(p)) break;
      b = p;
    }
    return b;
  };
  const rect = (r) => ({ left: r.left, top: r.top, width: r.width, height: r.height });
  const union = (rects) => {
    const rs = rects.filter((r) => r.width > 0 && r.height > 0);
    if (!rs.length) return null;
    const l = Math.min(...rs.map((r) => r.left)), t = Math.min(...rs.map((r) => r.top));
    const r = Math.max(...rs.map((x) => x.left + x.width)), b = Math.max(...rs.map((x) => x.top + x.height));
    return { left: l, top: t, width: r - l, height: b - t };
  };
  const fonts = (s) => ({
    color: s.color,
    font_family: s.fontFamily,
    font_size: s.fontSize,
    font_weight: s.fontWeight,
  });

  // Texts: each text node belongs to its block; a block's text is its text nodes in document order.
  const blocks = new Map();
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  for (let n = walker.nextNode(); n; n = walker.nextNode()) {
    const el = n.parentElement;
    if (!el || !n.textContent.trim() || SKIP.has(el.tagName) || el.closest("svg")) continue;
    const b = blockOf(el);
    if (!blocks.has(b)) blocks.set(b, []);
    blocks.get(b).push(n);
  }
  const elements = [];
  for (const [b, nodes] of blocks) {
    if (!shown(b)) continue;
    const range = document.createRange();
    const rects = [];
    for (const n of nodes) {
      range.selectNodeContents(n);
      rects.push(...[...range.getClientRects()].map(rect));
    }
    const box = union(rects);
    if (!box) continue;
    const text = nodes.map((n) => n.textContent).join("").replace(/\s+/g, " ").trim();
    elements.push({ kind: "text", tag: b.tagName.toLowerCase(), text, ...box, ...fonts(style(b)) });
  }

  // Images and shapes.
  for (const el of document.body.querySelectorAll("*")) {
    if (SKIP.has(el.tagName) || (el.closest("svg") && el.tagName.toLowerCase() !== "svg")) continue;
    const s = style(el);
    const tag = el.tagName.toLowerCase();
    const media = ["img", "svg", "video", "canvas", "picture"].includes(tag) || /url\(/.test(s.backgroundImage);
    const fill = s.backgroundColor;
    if (!media && (!fill || /rgba\([^)]*,\s*0\)$/.test(fill) || fill === "transparent")) continue;
    if (!shown(el)) continue;
    elements.push({
      kind: media ? "image" : "shape",
      tag,
      text: null,
      ...rect(el.getBoundingClientRect()),
      color: media ? null : fill,
      font_family: null,
      font_size: null,
      font_weight: null,
    });
  }
  return { width: W, height: H, url: location.href, title: document.title, elements };
}
