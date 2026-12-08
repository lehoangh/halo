"""Write reproducible design-remix rows as JSONL.

    python scripts/environments/preparation/prepare_design_remix.py OUT_DIR --lica-seeds DIR --lica-layouts DIR --genposter DIR [--seed 0]

Designs come from two public sets, both turned into graphs by halo.environments.tasks.design.design_graph:

- LICA (CC BY 4.0): the 630 layouts html_remix/make_seeds.py kept (their HTML renders match LICA's own PNG), with
  its split by template: 520 train, 61 dev, 49 test.
- GenPoster-100K (CC BY-NC 4.0): the 501-poster sample from html_remix/genposter_sample.py, split 80/10/10 by a
  hash of the poster ID. Only its text layers are nodes.

Each row is one instruction about one design (halo.environments.tasks.design.remix_task). Rows differ in the operation, the number of
steps in the target's chain, and whether the chain breaks. Element IDs are random per row. Splits:

| split      | designs          | steps | rows per design |
|------------|------------------|-------|-----------------|
| train      | train            | 1-3   | 6               |
| dev        | dev              | 1-3   | 3               |
| test       | test             | 1-3   | 4               |
| test_long  | test             | 4     | 2               |
| train_long | train            | 4     | 0 (off)         |

train_long holds 4-step rows on the train designs for RL past a fine-tune that saw only 1-3 steps; ask for it with
`--per-design train=6,dev=3,test=4,test_long=2,train_long=2`. It is drawn last, so the other splits stay the same rows.

15% of rows break: one step of the chain has no element, so the right reply is no edit. The call budget is the
fewest calls that solve the row as if it did not break, plus one, so the budget does not reveal a break.
"""

import argparse
import hashlib
import json
import pathlib
import random

from halo.environments.tasks.design.design_graph import build_edges, build_genposter_design, build_lica_design
from halo.environments.tasks.design.remix_rows import build_split, split_stats

# -- design sources --------------------------------------------------------------------------------------------------


def bucket(key: str) -> str:
    h = int(hashlib.sha256(key.encode()).hexdigest(), 16) % 10
    return "train" if h < 8 else "dev" if h == 8 else "test"


def read_designs(lica_seeds: pathlib.Path, lica_layouts: pathlib.Path, genposter: pathlib.Path) -> dict:
    designs = {"train": [], "dev": [], "test": []}
    for split in designs:
        for line in (lica_seeds / f"{split}.jsonl").read_text().splitlines():
            seed = json.loads(line)
            layout = json.loads((lica_layouts / seed["template_id"] / f"{seed['layout_id']}.json").read_text())
            designs[split].append({"source": "lica", "design_id": seed["layout_id"], **build_lica_design(layout)})
    for path in sorted((genposter / "meta").glob("*.json")):
        meta = json.loads(path.read_text())
        designs[bucket(meta["id"])].append(
            {"source": "genposter", "design_id": meta["id"], **build_genposter_design(meta)}
        )
    for split in designs:
        designs[split] = [d for d in designs[split] if sum(n["kind"] == "text" for n in d["nodes"].values()) >= 2]
        for d in designs[split]:
            d["edges"] = build_edges(d["nodes"])
    return designs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", help="directory to write train/dev/test/test_long.jsonl and stats.json into")
    ap.add_argument(
        "--lica-seeds",
        type=pathlib.Path,
        required=True,
        help="directory of the kept LICA layouts, one <split>.jsonl each",
    )
    ap.add_argument(
        "--lica-layouts",
        type=pathlib.Path,
        required=True,
        help="LICA layouts directory, <template_id>/<layout_id>.json",
    )
    ap.add_argument(
        "--genposter", type=pathlib.Path, required=True, help="GenPoster sample directory holding meta/*.json"
    )
    ap.add_argument("--seed", type=int, default=0, help="seed of the row generator")
    ap.add_argument("--per-design", default="train=6,dev=3,test=4,test_long=2", help="rows per design in each split")
    args = ap.parse_args()
    per = {k: int(v) for k, v in (p.split("=") for p in args.per_design.split(","))}
    rng = random.Random(args.seed)
    designs = read_designs(args.lica_seeds, args.lica_layouts, args.genposter)
    plan = {
        "train": ("train", (1, 2, 3)),
        "dev": ("dev", (1, 2, 3)),
        "test": ("test", (1, 2, 3)),
        "test_long": ("test", (4,)),
        "train_long": ("train", (4,)),
    }
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stats = {"seed": args.seed, "designs": {k: len(v) for k, v in designs.items()}}
    for name, (source_split, hops) in plan.items():
        if not per.get(name):
            continue
        rows = build_split(rng, designs[source_split], per[name], hops, name)
        with open(out / f"{name}.jsonl", "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        stats[name] = split_stats(rows)
    (out / "stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
