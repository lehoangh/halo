"""Write fine-tuning rows: each train row becomes its reference conversation (reference_solutions), in Halo's SFT form.

    python scripts/environments/preparation/prepare_design_remix_sft.py <train.jsonl> data/design_remix/v1.1/sft_train.jsonl \
        [--replay <replay.jsonl>]

Each output row has `prompt`, the whole conversation (system, user, the assistant's tool calls, the tool outputs and
the final JSON reply), and `tools`, the tool declarations the chat template renders (config: `tools_field: tools`).
Completion-only masking trains the assistant turns only. Rows from --replay (the base model's own answers to
general prompts, already in `prompt` form) are appended unchanged, to keep general skills.
"""

import argparse
import json
import random

from halo.environments.tasks.design.reference_solutions import conversation
from halo.environments.tasks.design.remix_task import SYSTEM_PROMPT

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "find",
            "description": "List the text elements whose text contains the given text (case-insensitive).",
            "parameters": {
                "type": "object",
                "properties": {"text": {"type": "string", "description": "Text to look for"}},
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect",
            "description": "Read one element's attributes and its edges to neighbouring elements.",
            "parameters": {
                "type": "object",
                "properties": {"id": {"type": "string", "description": "An element ID"}},
                "required": ["id"],
            },
        },
    },
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rows", help="design-remix rows (train.jsonl)")
    ap.add_argument("out", help="JSONL to write the SFT conversations to")
    ap.add_argument("--replay", help="JSONL of general rows in SFT form, appended as they are")
    ap.add_argument("--seed", type=int, default=0, help="seed of the final shuffle")
    args = ap.parse_args()
    out = []
    with open(args.rows) as f:
        for line in f:
            row = json.loads(line)
            out.append({"id": row["id"], "prompt": conversation(row, SYSTEM_PROMPT), "tools": json.dumps(TOOLS)})
    n_task = len(out)
    if args.replay:
        with open(args.replay) as f:
            for line in f:
                r = json.loads(line)
                out.append({"id": r["id"], "prompt": r["prompt"], "tools": None})
    random.Random(args.seed).shuffle(out)
    with open(args.out, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(f"{n_task} task rows, {len(out) - n_task} replay rows -> {args.out}")


if __name__ == "__main__":
    main()
