"""Write design-remix splits whose rows add an entrance animation after the edit (remix_rows.add_animation): the
same designs, edits and grader as prepare_design_remix.py, from a seed of their own, so the shipped splits do not
change.

    python competition/make_animate_split.py OUT_DIR --lica-seeds DIR --lica-layouts DIR --genposter DIR [--seed 0]

| split          | designs | steps | rows per design | animated |
|----------------|---------|-------|-----------------|----------|
| test_animate   | test    | 1-3   | 4               | all      |
| train_animate  | train   | 1-3   | 6               | half     |
| test_animate_group  | test  | 1-3 | up to 4         | all, a group each (group_animation) |
| train_animate_group | train | 1-3 | up to 3         | all, a group each |

train_animate keeps half its rows plain, so a model trained on it keeps the plain task. The group splits come from
an rng of their own, so the first two do not change. Evaluate with
`--context_fields design expected budget expected_animations`.
"""

import argparse
import json
import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts" / "environments" / "preparation"))

from prepare_design_remix import read_designs  # noqa: E402

from halo.environments.tasks.design.group_animation import GROUP_OPS, add_group_animation, group_stats  # noqa: E402
from halo.environments.tasks.design.remix_rows import (  # noqa: E402
    build_animated_split,
    build_clause_split,
    split_stats,
)

PLAN = {"test_animate": ("test", 4, 1.0), "train_animate": ("train", 6, 0.5)}
GROUP_PLAN = {"test_animate_group": ("test", 4), "train_animate_group": ("train", 3)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--lica-seeds", type=pathlib.Path, required=True)
    ap.add_argument("--lica-layouts", type=pathlib.Path, required=True)
    ap.add_argument("--genposter", type=pathlib.Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(f"animate-{args.seed}")
    designs = read_designs(args.lica_seeds, args.lica_layouts, args.genposter)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stats = {"seed": args.seed}
    for name, (source, per_design, rate) in PLAN.items():
        rows = build_animated_split(rng, designs[source], per_design, (1, 2, 3), name, rate)
        with open(out / f"{name}.jsonl", "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        stats[name] = split_stats(rows)
    group_rng = random.Random(f"animate-group-{args.seed}")
    for name, (source, per_design) in GROUP_PLAN.items():
        rows = build_clause_split(
            group_rng, designs[source], per_design, (1, 2, 3), name, GROUP_OPS, add_group_animation
        )
        with open(out / f"{name}.jsonl", "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        stats[name] = {**split_stats(rows), **group_stats(rows)}
    (out / "stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    print(json.dumps(stats, indent=1))  # noqa: T201


if __name__ == "__main__":
    main()
