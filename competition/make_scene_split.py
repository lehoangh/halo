"""Write design-remix splits whose rows stage a 2.5D parallax scene after the edit (scene_rows.add_scene): the same
designs, edits and grader as prepare_design_remix.py, from a seed of their own, so no other split changes.

    python competition/make_scene_split.py OUT_DIR --lica-seeds DIR --lica-layouts DIR --genposter DIR [--seed 0]

| split       | designs | steps | rows per design |
|-------------|---------|-------|-----------------|
| test_scene  | test    | 1-3   | up to 4         |
| train_scene | train   | 1-3   | up to 3         |

Evaluate with `--context_fields design expected budget expected_scene`. Statistics go to scene_stats.json.
"""

import argparse
import json
import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts" / "environments" / "preparation"))

from prepare_design_remix import read_designs  # noqa: E402

from halo.environments.tasks.design.remix_rows import OPS, build_clause_split, split_stats  # noqa: E402
from halo.environments.tasks.design.scene_rows import add_scene, scene_stats  # noqa: E402

PLAN = {"test_scene": ("test", 4), "train_scene": ("train", 3)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--lica-seeds", type=pathlib.Path, required=True)
    ap.add_argument("--lica-layouts", type=pathlib.Path, required=True)
    ap.add_argument("--genposter", type=pathlib.Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(f"scene-{args.seed}")
    designs = read_designs(args.lica_seeds, args.lica_layouts, args.genposter)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stats = {"seed": args.seed}
    for name, (source, per_design) in PLAN.items():
        rows = build_clause_split(rng, designs[source], per_design, (1, 2, 3), name, OPS, add_scene)
        with open(out / f"{name}.jsonl", "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        stats[name] = {**split_stats(rows), **scene_stats(rows)}
    (out / "scene_stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    print(json.dumps(stats, indent=1))  # noqa: T201


if __name__ == "__main__":
    main()
