"""Write harder design-remix splits: the same designs, operations and grader as prepare_design_remix.py, with longer
target chains. MAX_TURNS is 12 and the budget is the fewest calls plus one, so a chain holds at most 7 steps.

    python competition/make_hard_split.py OUT_DIR --lica-seeds DIR --lica-layouts DIR --genposter DIR \
        [--seed 0] [--hops 5,6,7] [--per-design test_hard=4,train_hard=4] [--slack 1]

--slack is the number of calls the budget allows beyond the fewest that solve the row (the shipped rows use 1). With
--slack 0 the files are named test_hard_tight and train_hard_tight; the rows are the same ones, with the budget and
the "Call budget" line of the prompt changed.

test_hard draws on the test designs and train_hard on the train designs, so a model trained on train_hard never sees
a test design. The rows come from a seed of their own, so they do not shift the shipped splits.
"""

import argparse
import json
import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts" / "environments" / "preparation"))

from prepare_design_remix import read_designs  # noqa: E402

from halo.environments.tasks.design.remix_rows import build_split, split_stats  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--lica-seeds", type=pathlib.Path, required=True)
    ap.add_argument("--lica-layouts", type=pathlib.Path, required=True)
    ap.add_argument("--genposter", type=pathlib.Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hops", default="5,6,7", help="chain lengths to draw from")
    ap.add_argument("--per-design", default="test_hard=4,train_hard=4")
    ap.add_argument("--slack", type=int, default=1, help="calls allowed beyond the fewest that solve the row")
    args = ap.parse_args()
    per = {k: int(v) for k, v in (p.split("=") for p in args.per_design.split(","))}
    hops = tuple(int(h) for h in args.hops.split(","))
    rng = random.Random(f"hard-{args.seed}")
    designs = read_designs(args.lica_seeds, args.lica_layouts, args.genposter)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stats = {"seed": args.seed, "hops": hops}
    for name, source in (("test_hard", "test"), ("train_hard", "train")):
        if not per.get(name):
            continue
        rows = build_split(rng, designs[source], per[name], hops, name)
        if args.slack != 1:
            for row in rows:
                new = row["min_calls"] + args.slack
                row["prompt"] = row["prompt"].replace(
                    f"Call budget: {row['budget']} tool calls", f"Call budget: {new} tool calls", 1
                )
                row["budget"] = new
            name += "_tight"
        with open(out / f"{name}.jsonl", "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        stats[name] = split_stats(rows)
    (out / "stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    print(json.dumps(stats, indent=1))  # noqa: T201


if __name__ == "__main__":
    main()
