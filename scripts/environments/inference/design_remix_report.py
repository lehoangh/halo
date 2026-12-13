"""Metrics from the trajectory files Halo's eval_env.py writes (--trajectory_dir), beyond its own summary.

    python scripts/environments/inference/design_remix_report.py <trajectories.jsonl> ... [--json metrics.json]

Each design-remix episode is re-graded with remix_task.grade against its dataset row (joined on `id`); a
disagreement with the reward Halo stored is an error. Files from other environments (the general-skills check)
report their success rate. Intervals are 95% percentile bootstraps over rows, 2000 resamples, seed 0.

Failure causes, for answerable rows: no_json (no parsable reply), invalid (unknown element or attribute),
false_no_edit (replied no edit), wrong_target (edited other elements than the expected ones), wrong_value (right
elements, wrong values), over_budget. For broken chains: false_edit (edited anything). On a row that also asks for
an animation (``expected_animations``), with the edits right: animation_invalid (a spec parse_spec refuses) or
animation_wrong (one that plays differently); on one that stages a scene (``expected_scene``), scene_invalid or
scene_wrong the same way.
"""

import argparse
import json
import os
import random
import sys
from collections import defaultdict

from halo.environments.tasks.design.remix_task import grade

BOOTSTRAP, SEED = 2000, 0


def read_trajectories(path):
    meta, episodes = None, []
    with open(path) as f:
        for line in f:
            if line.strip():
                record = json.loads(line)
                if record.get("type") == "meta":
                    meta = record
                elif record.get("type") == "episode":
                    episodes.append(record)
    if meta is None:
        raise ValueError(f"{path}: no meta record")
    return meta, episodes


def bootstrap(values):
    if not values:
        return None
    rng, n = random.Random(SEED), len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(BOOTSTRAP))
    return [round(means[int(0.025 * BOOTSTRAP)], 4), round(means[int(0.975 * BOOTSTRAP) - 1], 4)]


def cause(g):
    if g["reward"] == 1:
        return "correct"
    if g["over_budget"]:
        return "over_budget"
    if not g["parsed"]:
        return "no_json"
    if not g["valid"]:
        return "invalid"
    if g["edits_correct"]:  # only an animation or scene row gets here with the edits right
        if not g["animation_correct"]:
            return "animation_wrong" if g["animation_valid"] else "animation_invalid"
        return "scene_wrong" if g["scene_valid"] else "scene_invalid"
    if not g["answerable"]:
        return "false_edit"
    if g["abstained"]:
        return "false_no_edit"
    return "wrong_value" if g["right_targets"] else "wrong_target"


def summarise(path):
    meta, episodes = read_trajectories(path)
    dataset = meta.get("dataset") or meta.get("config", {}).get("dataset")
    rows = {}
    if dataset and os.path.isfile(dataset):
        with open(dataset) as f:
            rows = {r["id"]: r for r in map(json.loads, f)}
    per_row, causes, by = defaultdict(list), defaultdict(int), defaultdict(list)
    mismatches = 0
    for ep in episodes:
        info = ep.get("info") or {}
        row_id = ep.get("id")
        row = rows.get(row_id)
        if row is None:  # not a design-remix file: keep Halo's reward
            per_row[row_id].append(float(ep.get("reward", 0)))
            continue
        calls = info.get("tool_calls_made", 0)
        g = grade(
            info.get("final_response"),
            calls,
            json.loads(row["design"]),
            row["expected"],
            row["budget"],
            row.get("expected_animations"),
            row.get("expected_scene"),
        )
        if abs(g["reward"] - float(ep.get("reward", g["reward"]))) > 1e-9:
            mismatches += 1
        per_row[row_id].append(g["reward"])
        causes[cause(g)] += 1
        for key in ("op", "hops", "source", "effect", "scene_relation", "scene_middle_edge"):
            if row.get(key) is not None:
                by[f"{key}={row[key]}"].append(g["reward"])
    means = [sum(v) / len(v) for v in per_row.values()]
    n_eps = sum(len(v) for v in per_row.values())
    out = {
        "file": path,
        "model": meta.get("model"),
        "rows": len(per_row),
        "episodes": n_eps,
        "success": round(sum(means) / len(means), 4) if means else None,
        "ci95": bootstrap(means),
        "success_at_k": round(sum(max(v) for v in per_row.values()) / len(per_row), 4) if per_row else None,
        "mixed_groups": round(sum(0 < sum(v) < len(v) for v in per_row.values()) / len(per_row), 4)
        if per_row
        else None,
        "causes": {k: round(v / n_eps, 4) for k, v in sorted(causes.items())},
        "by": {k: round(sum(v) / len(v), 4) for k, v in sorted(by.items())},
        "regrade_mismatches": mismatches,
    }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", help="trajectory files eval_env.py wrote")
    ap.add_argument("--json", help="also write the metrics to this JSON file")
    args = ap.parse_args()
    results = [summarise(p) for p in args.files]
    for r in results:
        print(json.dumps(r, indent=1))
    if any(r["regrade_mismatches"] for r in results):
        print("ERROR: re-graded rewards disagree with Halo's", file=sys.stderr)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
