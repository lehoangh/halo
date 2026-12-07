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

## Evaluation

```bash
python scripts/environments/inference/eval_env.py --env_type design_remix --dataset <test.jsonl> \
    --context_fields design expected budget --base_url <server>/v1 --model <model> --num_samples 4
```

`scripts/environments/inference/design_remix_report.py` re-grades an eval's trajectory file against its rows and breaks success down by edit, chain length and design source, with a bootstrap interval and the failure causes. `scripts/environments/inference/scripted_design_server.py` serves the reference policy (`oracle`, scores 1.0) and an always-no-edit policy (`no_edit`) behind an OpenAI-compatible endpoint, to check the pipeline end to end without a model.
