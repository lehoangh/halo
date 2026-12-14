# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal
- Team lead: @lehoangh
- Branch of the public fork that holds the final code: work

## What changed and why

Ministral 3 8B Instruct learns to make one edit to a graphic design it cannot see. The design is a graph of its texts, images and shapes and their spatial and style relations, and the model reads it only through two tools, `find` and `inspect`, within a call budget, then replies with the edit as JSON. The new `design_remix` environment (`halo/environments/tasks/design/`) grades a reply by applying it to the design: 1 for exactly the expected design within the budget, 0 otherwise. Its scripts in `scripts/environments/preparation/` build the rows from LICA and GenPoster-100K designs and 5,924 reference conversations, the fewest tool calls that solve each row. LoRA SFT with Halo on those conversations, merged into the base weights, is the model.

Follow-ups that leave the submitted model as it is extend the same environment (writeup, "Four follow-ups"). The latest is a 2.5D parallax scene (`scene.py`, `scene_rows.py`): after the edit, the instruction names the front and middle layers by graph edges and gives a camera move, and the model stages the shot it is asked for by working out which elements those edges mean. SFT from the group-animation model lifts success on 285 held-out scene rows from 0.554 to 0.953 over 3 seeds. That model is public as [picuti-nckh/Ministral-3-8B-design-remix-scene](https://huggingface.co/picuti-nckh/Ministral-3-8B-design-remix-scene), and the follow-ups' splits and SFT mixes are in the dataset.

## Result

Task success on the test split (329 rows on held-out designs, 1- to 3-step chains) rises from **0.234** for the base model to **0.969**. Success is the mean reward per row, then over rows: the fraction of rows solved. 4 samples per row at temperature 0.7, at most 2,048 tokens per turn, eval seeds 0, 1 and 2, mean over the seeds; one H100, vLLM 0.32.0, the same server flags for both models. Training seed 42.

| Point | Base | Ours |
|---|---|---|
| test, 1-3 steps, 329 rows | 0.234 | 0.969 |
| test_long, 4 steps, 126 rows | 0.199 | 0.968 |
| seed1_test, fresh rows, 1-3 steps, 317 rows | 0.261 | 0.963 |
| seed1_test_long, fresh rows, 4 steps, 120 rows | 0.177 | 0.954 |
| MMLU-Pro, 1,400 questions, lenient re-grade | 0.545 | 0.599 |
| MMLU-Pro, 1,400 questions, exam_qa grade as written | 0.327 | 0.356 |
| MMLU-Pro, 100 questions each, lenient: biology, business, chemistry, computer science, economics | 0.753, 0.480, 0.653, 0.557, 0.557 | 0.780, 0.673, 0.693, 0.643, 0.623 |
| engineering, health, history, law, math | 0.533, 0.587, 0.513, 0.330, 0.510 | 0.520, 0.610, 0.510, 0.290, 0.707 |
| other, philosophy, physics, psychology | 0.533, 0.433, 0.567, 0.630 | 0.530, 0.493, 0.697, 0.620 |
| Plain chat, 81 replies with a tool call or edit JSON | 0 | 0 |

## How to reproduce

```bash
bash competition/eval_design_remix.sh picuti-nckh/Ministral-3-8B-design-remix 0
```

One H100, about 7 minutes for one model and one seed with the weights cached; the 17.9 GB download comes on top. The same script scores the base model (`bash competition/eval_design_remix.sh mistralai/Ministral-3-8B-Instruct-2512-BF16 <seed>`). It needs vLLM, which Halo's training image does not hold, and Halo's eval runner does not run in the vLLM image. With `vllm` on PATH the script starts the server itself. Otherwise start the server from Halo's vLLM image on the same node and point the script at it (`127.0.0.1` when both containers use the host network); the script prints these lines when it finds no vllm:

```bash
docker run -d --gpus all --ipc host --network host public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 <model> \
  --port 8000 --served-model-name policy --config-format hf --load-format hf --tokenizer-mode hf \
  --max-model-len 16384 --gpu-memory-utilization 0.9 --enable-prefix-caching --enable-auto-tool-choice \
  --tool-call-parser mistral --api-server-count 8
BASE_URL=http://127.0.0.1:8000/v1 bash competition/eval_design_remix.sh <model> <seed>
```

Without `--tool-call-parser mistral` no tool call is read and both models score near 0. The script waits for the server to load and refuses one that serves another name or another window. Training: `finetune.command` in the manifest downloads `sft_train_v2.jsonl`, runs the recipe `examples/sft/ministral3/ministral3-8b-design-remix-lora-v2.yaml` and merges the adapter. The dataset card of `picuti-nckh/halo-design-remix` gives the commands that rebuild every training and eval file from its `sources/`.

## What it builds on

- [LICA public sample](https://huggingface.co/datasets/lica-world/lica-dataset), CC BY 4.0: the layouts.
- [GenPoster-100K](https://huggingface.co/datasets/creative-graphic-design/GenPoster100K), CC BY-NC 4.0: the posters' text layers.
- [GSAP](https://gsap.com) 3.15.1, GreenSock's standard no-charge licence: the ease definitions the animation follow-up's grader copies.

## Limits

The edits are synthetic: nine edit types over text, colour, font and position, on 630 LICA layouts and the text layers of 501 GenPoster posters. The model never sees the design as an image, and a reply scores only if it matches the one expected edit exactly. GenPoster's licence makes the dataset non-commercial. Measured on H100 with vLLM 0.32.0 only. On MMLU-Pro, five of 14 subjects fell, by 0.04 at most. Halo's exam_qa patterns miss a bolded letter, "Answer: X" and a last line holding only the letter, so MMLU-Pro reads low as written for both models; the lenient re-grade (`competition/general_check.py regrade`) reads those too.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @lehoangh, 2026-12-07
