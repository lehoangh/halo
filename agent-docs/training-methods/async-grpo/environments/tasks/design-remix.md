# Design Remix Environment

`DesignRemixEnvironment` (`halo/environments/tasks/design/remix_environment.py`, registry name `design_remix`) asks for one edit to a graphic design the model cannot see. The design is a graph: its elements (texts, images, shapes) are the nodes, and their spatial and style relations are the edges. The model reads it only through two native tools, within a call budget the instruction states. Standard library only; the graph travels in episode context, never in the prompt.

## Rows

A row is one instruction about one design (`halo/environments/tasks/design/remix_rows.py`). It names its target by a start text and a chain of edges ("start at the text "SALE" and step below, then right") and asks for one of nine edits: recolour, retext, copy another text's style, align left, place below, centre, scale the font, recolour a colour group, swap two texts. In 15% of rows one step of the chain has no element, and the right reply is no edit. The budget is the fewest calls that solve the row as if it did not break, plus one, so it does not reveal a break. Element IDs are random per row.

| Column | Holds |
|---|---|
| `prompt` | The instruction |
| `design` | The graph as JSON text: canvas size, `nodes`, `edges` |
| `expected` | The changes the edit makes, `{element ID: {attribute: value}}` |
| `budget` | The call budget |
| `answer` | The reference reply, which `requires_answer` needs |

```yaml
environment_type: design_remix
context_fields: [design, expected, budget]
```

`scripts/environments/preparation/prepare_design_remix.py` builds the rows from LICA layouts and GenPoster-100K text layers (`halo/environments/tasks/design/design_graph.py` turns each into a graph). The generator is seeded and does not depend on string hashing, so one seed writes the same files on every run. `prepare_design_remix_sft.py` turns train rows into fine-tuning conversations: the fewest calls that solve the row, their real replies and the reference answer (`reference_solutions.py`).

## Tools

- `find(text)`: the text elements whose text contains `text`, case-insensitive, with their IDs.
- `inspect(id)`: one element's kind, role, text, box, colour and font, and its edges: `above`, `below`, `left`, `right` (the nearest element on that side that overlaps it on the other axis), `container` (the smallest element whose box holds it), `same_color` and `same_font` (lists).

A call past the budget returns a refusal and still counts. Calls are counted per episode, so concurrent rollouts never share a count.

## Reward

The reply is JSON, `{"edits": [{"id": ..., "set": {attribute: value}}]}`, with `text`, `color`, `font_family`, `font_size`, `font_weight`, `left` and `top` editable (`halo/environments/tasks/design/remix_task.py`). It scores 1 when applying it to the design gives exactly the expected design and the episode stayed within its budget, and 0 otherwise: a missed change, an extra change, an unknown element or attribute and a reply over the budget all score 0. Numbers match within 1 px (font weight exactly), colours as `#rrggbb`, font families case-blind. `rollout_metrics` adds `outcome/answerable`, `outcome/abstained`, `outcome/over_budget`, `outcome/valid`, `outcome/right_targets` and `episode/tool_calls`.

## Entrance animations

A row can also ask for an entrance animation after the edit (`add_animation` in `remix_rows.py`): the target, and for a text swap the other text a stagger later, plays one of seven effects (fade, rise, drop, slide from either side, pop, spin), each a set of `fromTo` tweens the instruction spells out, over a stated duration and ease, from a stated start. A quarter of these instructions name no ease, so the reply takes GSAP's default, `power1.out`. The clause names only elements the edit already reaches, so the call budget does not change. Over a broken chain the clause stays and the right reply has no edits and no animations.

The reply then adds `"animations"`: a list of tweens `{"id", "property", "from", "to", "duration", "delay", "ease"}` on one GSAP timeline, `delay` being the start in seconds (default 0) and `ease` one of GSAP's `none`, `power1`–`power4`, `sine` and `back` in their `.in`, `.out` and `.inOut` forms, a bare name being `.out` (`halo/environments/tasks/design/animation.py`). Properties are `opacity`, `x`, `y`, `scale` and `rotation`. Each tween runs as `tl.fromTo(el, {[property]: from}, {[property]: to, duration, ease}, delay)` on a paused `gsap.timeline()` (`gsap_timeline_js`), so a fromTo holds its `from` value before its start. An unknown key, element, property or ease, a value out of range and two tweens on one (element, property) pair make the spec invalid.

The row's `expected_animations` column holds the expected spec as JSON text, or null on a row with no animation clause, whose `animations` key is then ignored. With it, a reply scores 1 only when its edits are right and its spec plays the same: the same (element, property) pairs, each within 0.02 (opacity, scale), 1 px (x, y) or 1° (rotation) at 41 evenly spaced times over both timelines. So an ease alias or a reordered list scores the same. The ease formulas are GSAP 3.15.1's; `competition/check_animation_gsap.py` seeks a real GSAP timeline in Node at 200 times per ease and finds every value within 5e-7 of `value_at`. `rollout_metrics` adds `outcome/edits_correct`, `outcome/animation_valid` and `outcome/animation_correct` on these rows.

```yaml
context_fields: [design, expected, budget, expected_animations]
```

`competition/make_animate_split.py` writes `test_animate` (every row animated, on the test designs) and `train_animate` (half animated, on the train designs) from a seed of its own, so the shipped splits do not change.

A group animation names a set and an order instead of elements: the target and every element in its `same_color` or `same_font` edge play one effect in turn, each a stated stagger after the one before, top to bottom by `top` or left to right by `left` (`add_group_animation` in `group_animation.py`). A group holds 2 to 5 elements, and neighbours lie at least 4 px apart on the stated key, so the order has one reading. The model has to inspect every member to read its position. So the budget is the reference solution's calls plus one: `reference_calls` adds an inspect of the target and of each member not read yet. Over a broken chain the budget counts a group of random size, so it does not reveal the break. `make_animate_split.py` also writes `test_animate_group` and `train_animate_group`, every row with a group, from an rng of their own, so the other two splits do not change.

## Parallax scenes

A row can instead stage a 2.5D parallax shot after the edit (`add_scene` in `scene_rows.py`): the target and every element in its `same_color` or `same_font` edge go on the front layer, the element in one of the target's single edges (`container`, `above`, `below`, `left`, `right`) on the middle layer, and every other element stays on the back layer, while one camera move (`dolly_left`, `dolly_right`, `crane_up`, `crane_down` or `push_in`) travels a stated distance over a stated time. The edges are the design's edges before the edit, as `inspect` reports them, so a move edit does not change which elements are staged. The instruction names the edges, not the elements, so the model has to inspect the target: `reference_calls` adds that inspect when the edit does not read the target, and the budget is the reference solution's calls plus one. Over a broken chain the budget counts that inspect too, so it does not reveal the break, and the right reply has no edits and an empty scene.

The reply then adds `"scene": {"front": [IDs], "middle": [IDs], "camera": {"move", "px", "duration"}}` (`halo/environments/tasks/design/scene.py`). A key besides these, an unknown element, an element on both layers, an unknown move, a travel outside (0, 500] px or a duration outside (0, 20] s makes the scene invalid. The row's `expected_scene` column holds the expected scene as JSON text (`{}` over a broken chain), or null on a row with no scene clause, whose `scene` key is then ignored. With it, a reply scores 1 only when its edits are right and its scene has the same layers and move, the travel within 1 px and the duration within 0.05 s. `rollout_metrics` adds `outcome/edits_correct`, `outcome/scene_valid` and `outcome/scene_correct` on these rows.

```yaml
context_fields: [design, expected, budget, expected_scene]
```

`competition/make_scene_split.py` writes `test_scene` and `train_scene`, every row with a scene, from a seed of its own.

## Evaluation

```bash
python scripts/environments/inference/eval_env.py --env_type design_remix --dataset <test.jsonl> \
    --context_fields design expected budget --base_url <server>/v1 --model <model> --num_samples 4
```

`scripts/environments/inference/design_remix_report.py` re-grades an eval's trajectory file against its rows and breaks success down by edit, chain length, design source and animation effect, with a bootstrap interval and the failure causes (`animation_invalid` and `animation_wrong` when the edits are right and the animation is not, `scene_invalid` and `scene_wrong` likewise for a scene). `scripts/environments/inference/scripted_design_server.py` serves the reference policy (`oracle`, scores 1.0) and an always-no-edit policy (`no_edit`) behind an OpenAI-compatible endpoint, to check the pipeline end to end without a model.
