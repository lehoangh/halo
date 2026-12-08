"""General-skills check for the design-remix model: an MMLU-Pro sample and plain chat prompts.

    python competition/general_check.py build --mmlu-pro <TIGER-Lab/MMLU-Pro test parquet> --out data/general
    python competition/general_check.py report evals/general/policy__chat_prompts__seed0.jsonl ...
    python competition/general_check.py regrade evals/general/policy__mmlu_pro_sample__seed0.jsonl ...

`build` writes mmlu_pro_sample.jsonl (100 questions a subject, seed 0, columns prompt / choices / answer / category)
for Halo's exam_qa environment, and chat_prompts.jsonl for the chat task of modal_grpo.py's sample action, which
writes the trajectories the other two commands read. `report` counts replies that
show the design task leaking into ordinary chat: tool calls, edit JSON, a cut-off or empty reply. `regrade` scores
MMLU-Pro trajectories with exam_qa's letter patterns twice: as written, which must reproduce Halo's reward, and with
markdown emphasis removed and read leniently, since the patterns miss "**D**", "Answer: D" and a last line of "D".
"""

import argparse
import json
import random
import re
import statistics
from collections import defaultdict
from pathlib import Path

import pandas as pd

PER_SUBJECT = 100
CHAT_PROMPTS = [
    "Explain why the sky is blue in two or three sentences.",
    "Write a short, polite email to a landlord asking when a broken heater will be repaired.",
    "Summarise the plot of Romeo and Juliet in three sentences.",
    "Write a Python function that returns the n-th Fibonacci number, with a short docstring.",
    "A shop sells pens at $1.20 each or 10 for $10. What do 23 pens cost at the best price? Show your working.",
    "Translate into French: 'The meeting has been moved to Thursday afternoon.'",
    "Give me five ideas for a rainy Sunday at home with two young children.",
    "What are the main differences between a virus and a bacterium?",
    "Write a haiku about autumn leaves.",
    "I keep putting off a big project. Give me three practical tips.",
    "What is the capital of Australia, and why is it not Sydney?",
    "Explain what a hash table is to someone new to programming.",
    "Rewrite this sentence to sound more formal: 'Hey, can you send me that report ASAP?'",
    "List the planets of the solar system in order from the Sun.",
    "What does the SQL keyword JOIN do? Give a small example.",
    "Write a two-sentence product description for a reusable water bottle.",
    "A train leaves at 14:35 and the journey takes 2 hours 50 minutes. When does it arrive?",
    "What are the pros and cons of working from home? Answer as a short bulleted list.",
    "Describe the water cycle for a ten-year-old.",
    "Find the bug and fix it: def add(a, b): return a - b",
    "What is the difference between 'affect' and 'effect'?",
    "Suggest a name for a small coffee shop near a university, and explain the choice in one sentence.",
    "How do I turn a list of strings into a list of integers in Python?",
    "Give a one-paragraph summary of what photosynthesis is.",
    "What makes a good event poster? Give three tips.",
    "My flyer has a title, a photo and a sign-up button. How should I arrange them?",
    "Which colour would you pair with navy blue for a wedding invitation, and why?",
]
# exam_qa's multiple-choice patterns (halo.environments.tasks.qa), most specific first; the first match decides.
_LETTER = "[ABCDEFGHIJ]"
_CHOICE_PATTERNS = [
    re.compile(p)
    for p in (
        rf"(?i:answer\s+is)\s*:?\s*[(*]*({_LETTER})(?![A-Za-z])",
        rf"[\(\[]((?i:{_LETTER}))[\)\]]",
        rf"(?:^|\s)({_LETTER})[.):](?![A-Za-z])",
        rf"(?i:option|choice)\s+({_LETTER})(?![A-Za-z])",
        rf"^((?i:{_LETTER}))$",
    )
]
_EMPHASIS = re.compile(r"[*`]|__")
_STATED = re.compile(rf"(?i:answer)\s*(?:(?i:is)\s*)?:?\s*\(?({_LETTER})\)?(?![A-Za-z])")
_LAST_LINE = re.compile(rf"^\s*\(?({_LETTER})\)?[.):]?\s*$")
# Signs the design task leaks into chat: its tool names, its claim JSON, a raw tool-call token.
_LEAK = re.compile(r'"edits"\s*:|"set_style"|\bfind\(|\binspect\(|\[TOOL_CALLS\]')


def build(mmlu_pro: Path, out: Path) -> None:
    """Writes the MMLU-Pro sample, read from TIGER-Lab's test parquet, and the chat prompts into OUT."""
    frame = pd.read_parquet(mmlu_pro)
    rng = random.Random(0)
    rows = []
    for subject in sorted(frame.category.unique()):
        picked = frame[frame.category == subject].to_dict("records")
        for r in rng.sample(picked, PER_SUBJECT):
            rows.append({"id": f"mmlu_pro-{r['question_id']}", "prompt": r["question"],
                         "choices": list(r["options"]), "answer": r["answer"], "category": subject})  # fmt: skip
    rng.shuffle(rows)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "mmlu_pro_sample.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    with open(out / "chat_prompts.jsonl", "w") as f:
        f.writelines(json.dumps({"id": f"chat-{i:02d}", "prompt": p}) + "\n" for i, p in enumerate(CHAT_PROMPTS))
    print(f"{len(rows)} MMLU-Pro rows over {len(rows) // PER_SUBJECT} subjects, {len(CHAT_PROMPTS)} chat prompts")  # noqa: T201


def flags(reply: dict) -> list[str]:
    text = reply.get("content") or ""
    found = []
    if reply.get("tool_calls"):
        found.append("tool_call")
    if _LEAK.search(text) or text.lstrip().startswith("{"):
        found.append("design_json")
    if reply.get("finish_reason") == "length":
        found.append("cut_off")
    if not text.strip() and not reply.get("tool_calls"):
        found.append("empty")
    return found


def report(paths: list[Path]) -> None:
    by_model = defaultdict(list)
    for path in paths:
        by_model[path.name.split("__")[0]] += [json.loads(line) for line in path.read_text().splitlines()]
    for model, replies in by_model.items():
        counts = defaultdict(int)
        for r in replies:
            for flag in flags(r):
                counts[flag] += 1
        words = statistics.mean(len((r.get("content") or "").split()) for r in replies)
        clean = sum(not flags(r) for r in replies)
        print(f"{model}: {len(replies)} replies, {clean} clean, {dict(counts)}, mean {words:.0f} words")  # noqa: T201


def choice_letter(text: str) -> str | None:
    for pattern in _CHOICE_PATTERNS:
        match = pattern.search(text.strip())
        if match:
            return match.group(1).upper()
    return None


def lenient_letter(text: str) -> str | None:
    """With emphasis removed: the last stated answer ("answer is D", "Final answer: D"), else exam_qa's patterns, else
    a last line holding only a letter."""
    plain = _EMPHASIS.sub("", text)
    stated = _STATED.findall(plain)
    if stated:
        return stated[-1].upper()
    lines = [line for line in plain.splitlines() if line.strip()]
    last = _LAST_LINE.match(lines[-1]) if lines else None
    return choice_letter(plain) or (last.group(1) if last else None)


def regrade(paths: list[Path]) -> None:
    runs = defaultdict(list)
    for path in paths:
        eps = [json.loads(line) for line in path.read_text().splitlines()]
        eps = [e for e in eps if e.get("type") == "episode"]
        written = lenient = mismatches = unparsed = 0
        for e in eps:
            info = e["info"]
            text = info.get("final_response") or "" if info.get("completed") else ""
            as_written = choice_letter(text) == info["expected_answer"]
            mismatches += as_written != bool(e["reward"])
            letter = lenient_letter(text)
            unparsed += letter is None
            written += as_written
            lenient += letter == info["expected_answer"]
        n = len(eps)
        runs[path.name.split("__")[0]].append((written / n, lenient / n))
        print(f"{path.name}: n={n} as written {written / n:.3f} (mismatches with Halo {mismatches}), "  # noqa: T201
              f"lenient {lenient / n:.3f}, no letter found {unparsed}")  # fmt: skip
    for model, scores in runs.items():
        for label, column in (("as written", 0), ("lenient", 1)):
            values = [score[column] for score in scores]
            sd = statistics.stdev(values) if len(values) > 1 else 0.0
            print(f"{model} {label}: {statistics.mean(values):.3f} ± {sd:.3f} over {len(values)} seeds")  # noqa: T201


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--mmlu-pro", type=Path, required=True)
    b.add_argument("--out", type=Path, default=Path("data/general"))
    r = sub.add_parser("report")
    r.add_argument("paths", type=Path, nargs="+")
    g = sub.add_parser("regrade")
    g.add_argument("paths", type=Path, nargs="+")
    args = p.parse_args()
    if args.command == "build":
        build(args.mmlu_pro, args.out)
    elif args.command == "report":
        report(args.paths)
    else:
        regrade(args.paths)


if __name__ == "__main__":
    main()
