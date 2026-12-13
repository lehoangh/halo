"""Score the base model and a LoRA adapter on design remix with Halo's eval runner, per seed: one vLLM server on a
Modal GPU serves both, and eval_env.py runs on CPU in Halo's image against it through a tunnel guarded by a run key.

    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run competition/modal_eval.py \
        --adapter checkpoints/sft-ministral3-8b-design-remix-lora --seeds 0,1,2 [--split test] [--num-examples 20] \
        [--num-samples 4] [--max-workers 32] [--temperature 1.0] [--skip-base] \
        [--context-fields "design expected budget expected_animations"]  # the last one for animated splits

Relative paths resolve on the halo-runs volume; results land in evals/<name>/ there, one report per model and seed.
"""

import os
import secrets
import shlex
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

VOLUME_ROOT = "/mnt/halo"
BASE = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
ADAPTER_NAME = "design-remix"
# Ministral 3 starts its llama-4 query scale at 16,384 positions; vLLM's HF route applies none, so stay below it.
SERVER_FLAGS = (
    "--config-format hf --load-format hf --tokenizer-mode hf --max-model-len 16384 "
    "--enable-auto-tool-choice --tool-call-parser mistral --gpu-memory-utilization 0.9"
)

halo_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"PYTHONPATH": "/workspace", "HF_HOME": f"{VOLUME_ROOT}/hf", "TMPDIR": "/tmp"})
)
vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    # The image ships python3 only, and Modal reads the image's Python version through `python`.
    .run_commands(
        'command -v python || ln -s "$(command -v python3)" /usr/local/bin/python',
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'",
    )
    .env({"VLLM_SERVER_DEV_MODE": "0", "HF_HOME": f"{VOLUME_ROOT}/hf"})
)
if modal.is_local():
    halo_image = halo_image.add_local_dir(
        Path(__file__).resolve().parents[1],
        "/workspace",
        ignore=[".git", "data", "checkpoints", "**/__pycache__", "**/*.pyc"],
    )
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
app = modal.App("halo-eval")


def _on_volume(path: str) -> str:
    return path if path.startswith("/") else f"{VOLUME_ROOT}/{path}"


@app.function(image=halo_image, cpu=4, memory=16384, timeout=4 * 3600, volumes={VOLUME_ROOT: volume})
def score(
    base_url: str, api_key: str, model: str, split: str, seed: int, num_examples: int, out_dir: str, options: dict
) -> str:
    os.chdir("/workspace")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{model.replace('/', '_')}__{split}__seed{seed}"
    command = [
        "python", "scripts/environments/inference/eval_env.py",
        "--env_type", "design_remix",
        "--dataset", f"{VOLUME_ROOT}/data/design_remix/v1.1/{split}.jsonl",
        "--context_fields", *options["context_fields"].split(),
        "--group_by", "op",
        "--base_url", base_url, "--api_key", api_key, "--model", model,
        "--num_examples", str(num_examples), "--num_samples", str(options["num_samples"]), "--seed", str(seed),
        "--max_workers", str(options["max_workers"]),
        *(["--temperature", str(options["temperature"])] if options["temperature"] else []),
        "--max_tokens", "2048",  # per turn; the default 32768 exceeds the 16384-token window
        "--output_path", str(out / f"{stem}.json"), "--save_trajectories", str(out / f"{stem}.jsonl"),
    ]  # fmt: skip
    with open(out / f"{stem}.log", "w") as log:
        code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode
    volume.commit()
    report = (out / f"{stem}.log").read_text()
    return f"{stem} exit {code}\n{report[report.rfind('design_remix on') :] if 'design_remix on' in report else report[-3000:]}"


@app.function(
    image=vllm_image,
    gpu="H100",
    timeout=6 * 3600,
    volumes={VOLUME_ROOT: volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def serve_and_score(
    adapter: str, seeds: list[int], split: str, num_examples: int, name: str, skip_base: bool, options: dict
) -> list[str]:
    api_key = secrets.token_urlsafe(24)
    command = ["vllm", "serve", BASE, "--port", "8000", "--api-key", api_key, *shlex.split(SERVER_FLAGS)]
    models = [] if skip_base else [BASE]
    if adapter:
        command += [
            "--enable-lora",
            "--max-lora-rank",
            "64",
            "--lora-modules",
            f"{ADAPTER_NAME}={_on_volume(adapter)}",
        ]
        models.append(ADAPTER_NAME)
    server = subprocess.Popen(command)
    try:
        deadline = time.time() + 1800
        while True:
            if server.poll() is not None:
                raise RuntimeError(f"vllm serve exited with {server.returncode} before it answered /health")
            try:
                if urllib.request.urlopen("http://localhost:8000/health", timeout=5).status == 200:
                    break
            except OSError:
                pass
            if time.time() > deadline:
                raise TimeoutError("vllm serve did not answer /health within 30 minutes")
            time.sleep(5)
        with modal.forward(8000) as tunnel:
            out_dir = f"{VOLUME_ROOT}/evals/{name}"
            jobs = [
                (f"{tunnel.url}/v1", api_key, m, split, s, num_examples, out_dir, options)
                for m in models
                for s in seeds
            ]
            return list(score.starmap(jobs))
    finally:
        server.terminate()
        server.wait(timeout=120)


@app.local_entrypoint()
def main(
    adapter: str = "",
    seeds: str = "0,1,2",
    split: str = "test",
    num_examples: int = 0,
    name: str = "",
    num_samples: int = 4,
    max_workers: int = 32,
    temperature: float = 0.0,
    skip_base: bool = False,
    context_fields: str = "design expected budget",
):
    run_name = name or f"{Path(adapter).name or 'base'}-{split}"
    # num_examples 0 scores every row of the split; temperature 0 keeps the eval runner's default (0.7).
    if skip_base and not adapter:
        raise SystemExit("--skip-base needs --adapter: nothing would be scored")
    options = {
        "num_samples": num_samples,
        "max_workers": max_workers,
        "temperature": temperature,
        "context_fields": context_fields,
    }
    seed_list = [int(s) for s in seeds.split(",")]
    for report in serve_and_score.remote(adapter, seed_list, split, num_examples, run_name, skip_base, options):
        print(report, flush=True)  # noqa: T201
