"""Environmental GRPO on Modal in one container with two GPUs: the trainer on GPU 0 and a vLLM server on GPU 1, joined
by the NCCL weight push over loopback. A push cannot cross Modal containers: a tunnel maps one port, and the private
network is IPv6 while the weight-sync rendezvous is IPv4. The image is Halo's Hopper image plus the packages and
patches of Halo's vLLM 0.32.0 image in a separate environment, since the two stacks pin different torch builds.

    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run competition/modal_grpo.py --action check \
        --config examples/grpo/environmental/ministral3/ministral3-8b-design-remix-lora.yaml
    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run competition/modal_grpo.py --action merge \
        --adapter checkpoints/sft-ministral3-8b-design-remix-lora/checkpoint-290 \
        --out checkpoints/sft-ministral3-8b-design-remix-merged
    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run competition/modal_grpo.py --action train \
        --config examples/grpo/environmental/ministral3/ministral3-8b-design-remix-lora.yaml [--overrides "--max_steps=10"]
    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run competition/modal_grpo.py --action sample \
        --model checkpoints/sft-ministral3-8b-design-remix-merged [--adapter LORA_DIR] --splits test,test_long \
        --seeds 0,1,2 --num-samples 4 --temperature 0.7 --name NAME [--task exam_qa | chat] \
        [--context-fields "design expected budget expected_animations"] [--adapter-only]
    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run competition/modal_grpo.py --action rerun \
        --command "bash competition/eval_design_remix.sh mistralai/Ministral-3-8B-Instruct-2512-BF16 0"

The sample action runs Halo's eval runner on one GPU beside the server it scores, the model as "policy" and an
adapter on it as "lora", one run per split and seed; trajectories land in evals/NAME/ on the volume. --task exam_qa
scores multiple-choice splits of data/general (MMLU-Pro), and --task chat sends each prompt of a data/general split
once a seed with no system prompt and no tools, keeping the replies. The rerun action runs one shell command from the
checkout's root as a judge's rerun would: no Hugging Face token, and `vllm` on PATH as the vLLM image's server.
Paths under checkpoints/ and data/ resolve on the halo-runs volume, as in modal_sft.py.
"""

import json
import os
import shlex
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

VOLUME_ROOT = "/mnt/halo"
VLLM_REF = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
VLLM_ENV = "/opt/vllm-venv"
VLLM_SITE = f"{VLLM_ENV}/lib/python3.12/site-packages"
VLLM_PORT = 8000
# The flags docker-compose.vllm.yml passes for RL, plus Ministral 3's HF route at its 16,384-token scale start.
SERVER_FLAGS = (
    "--config-format hf --load-format hf --tokenizer-mode hf --max-model-len 16384 --gpu-memory-utilization 0.85 "
    '--dtype auto --weight-transfer-config \'{"backend": "nccl"}\' --moe-backend triton '
    "--return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching "
    "--enable-auto-tool-choice --tool-call-parser mistral"
)
# Plain serving for the sample action: no weight push, so none of the RL flags. One API server process renders and
# tokenizes every multi-turn prompt on one core and caps the engine at about 6 requests a second; 8 lift that cap.
SAMPLE_FLAGS = (
    "--config-format hf --load-format hf --tokenizer-mode hf --max-model-len 16384 --gpu-memory-utilization 0.9 "
    "--enable-prefix-caching --enable-auto-tool-choice --tool-call-parser mistral --api-server-count 8"
)
# Per task the eval runner scores: the dataset folder on the volume, its default context fields and its group_by.
EVAL_TASKS = {
    "design_remix": ("data/design_remix/v1.1", "design expected budget", "op"),
    "exam_qa": ("data/general", "choices", "category"),
}
SERVED_NAME = "policy"
LORA_NAME = "lora"
NCCL_ENV = {"NCCL_IB_DISABLE": "1", "NCCL_NET": "Socket", "NCCL_P2P_LEVEL": "NVL", "NCCL_DEBUG": "WARN"}

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands(f"python3 -m venv --without-pip {VLLM_ENV}")
    .dockerfile_commands(
        f"COPY --from={VLLM_REF} /usr/local/lib/python3.12/dist-packages {VLLM_SITE}",
        f"COPY --from={VLLM_REF} /opt/vllm_patches /opt/vllm_patches",
        f"COPY --from={VLLM_REF} /opt/nccl_compat /opt/nccl_compat",
    )
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HF_HOME": f"{VOLUME_ROOT}/hf",
            "HF_DATASETS_CACHE": f"{VOLUME_ROOT}/hf/datasets",
            "HALO_DATA_ROOT": VOLUME_ROOT,
            "TMPDIR": "/tmp",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
)
if modal.is_local():
    image = image.add_local_dir(
        Path(__file__).resolve().parents[1],
        "/workspace",
        ignore=[".git", "data", "checkpoints", "**/__pycache__", "**/*.pyc"],
    )
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
app = modal.App("halo-grpo", image=image)

with image.imports():
    import yaml


def _on_volume(path: str) -> str:
    return f"{VOLUME_ROOT}/{path}" if path.startswith(("checkpoints/", "data/")) else path


def _vllm_env(gpu: str) -> dict:
    """The vLLM image's environment over this container's: its packages and patches only, its NCCL wheel, and the
    driver libraries without the trainer's torch on the loader path."""
    env = dict(os.environ)
    env.update(NCCL_ENV)
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": gpu,
            "PYTHONPATH": "/opt/vllm_patches:/opt/nccl_compat",
            "LD_LIBRARY_PATH": "/usr/local/nvidia/lib64:/usr/local/nvidia/lib:/usr/local/cuda/lib64",
            "PATH": f"{VLLM_ENV}/bin:" + os.environ["PATH"],
            "VIRTUAL_ENV": VLLM_ENV,
            "VLLM_NCCL_SO_PATH": f"{VLLM_SITE}/nvidia/nccl/lib/libnccl.so.2",
            "VLLM_USE_V2_MODEL_RUNNER": "1",
            "VLLM_SERVER_DEV_MODE": "1",
            "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
        }
    )
    return env


VLLM_CLI = [f"{VLLM_ENV}/bin/python", "-c", "import sys; from vllm.entrypoints.cli.main import main; sys.exit(main())"]


PARSE_RECIPE = """
import sys
import yaml
from halo.configs.parser import HaloArgumentParser
from scripts.training.grpo.environmental import (AsyncRolloutConfig, EnvironmentalGRPOScriptArguments,
    EnvironmentConfig, GRPOConfig, ModelArguments, ParallelismArguments)
types = (EnvironmentalGRPOScriptArguments, EnvironmentConfig, AsyncRolloutConfig, GRPOConfig, ModelArguments,
         ParallelismArguments)
recipe = yaml.safe_load(open(sys.argv[1]))
recipe["use_cpu"] = True  # this check runs on a CPU, where bf16 training refuses; every key is still checked
for parsed in HaloArgumentParser(types).parse_dict(recipe):
    print(type(parsed).__name__, "parsed")
"""


@app.function(cpu=4, memory=16384, timeout=1800)
def check(config: str) -> int:
    """Halo's own vLLM image checks against the copied environment, the NCCL pin on both sides, and the recipe
    through Halo's parser."""
    steps = [
        ("vLLM image checks", [f"{VLLM_ENV}/bin/python", "/workspace/docker/vllm/verify_image.py", "release", "0.32.0"],
         _vllm_env("")),
        ("NCCL pin, vLLM side", [f"{VLLM_ENV}/bin/python", "/workspace/docker/nccl_pin.py", "/workspace/uv.lock",
                                 "--verify"], _vllm_env("")),
        ("NCCL pin, trainer side", ["python", "/workspace/docker/nccl_pin.py", "/workspace/uv.lock", "--verify"],
         dict(os.environ)),
        ("recipe parses", ["python", "-c", PARSE_RECIPE, f"/workspace/{config}"], dict(os.environ)),
        ("vLLM compiled ops", ["bash", "-c", f"ls {VLLM_SITE}/vllm | grep -E '^_.*[.]so$'; "
                               f"{VLLM_ENV}/bin/python -c 'import vllm._C' 2>&1 | tail -2"], _vllm_env("")),
    ]  # fmt: skip
    failed = 0
    for name, command, env in steps:
        run = subprocess.run(command, cwd="/workspace" if env.get("VIRTUAL_ENV") != VLLM_ENV else "/tmp", env=env,
                             capture_output=True, text=True)  # fmt: skip
        print(f"== {name}: exit {run.returncode}\n{run.stdout[-3000:]}{run.stderr[-3000:]}", flush=True)  # noqa: T201
        failed += run.returncode != 0
    return failed


@app.function(cpu=8, memory=98304, timeout=3600, volumes={VOLUME_ROOT: volume},
              secrets=[modal.Secret.from_name("huggingface-secret")])  # fmt: skip
def merge(adapter: str, out: str) -> int:
    os.chdir("/workspace")
    command = ["python", "scripts/after_training/merge_peft_adapters.py", "--adapter_dir", _on_volume(adapter),
               "--output_dir", _on_volume(out)]  # fmt: skip
    print("+", shlex.join(command), flush=True)  # noqa: T201
    code = subprocess.run(command).returncode
    volume.commit()
    return code


def _wait_for_server(server: subprocess.Popen, deadline_s: float) -> None:
    deadline = time.time() + deadline_s
    while True:
        if server.poll() is not None:
            raise RuntimeError(f"vllm serve exited with {server.returncode} before it answered /health")
        try:
            if urllib.request.urlopen(f"http://localhost:{VLLM_PORT}/health", timeout=5).status == 200:
                return
        except OSError:
            pass
        if time.time() > deadline:
            raise TimeoutError(f"vllm serve did not answer /health within {deadline_s:.0f} s")
        time.sleep(5)


@app.function(gpu="H100:2", cpu=16, memory=131072, timeout=5 * 3600, volumes={VOLUME_ROOT: volume},
              secrets=[modal.Secret.from_name("huggingface-secret")])  # fmt: skip
def train(config: str, overrides: list[str]) -> int:
    os.chdir("/workspace")
    recipe = yaml.safe_load(Path(config).read_text())
    for flag in [o for o in overrides if o.startswith("--output_dir=")]:
        recipe["output_dir"] = flag.removeprefix("--output_dir=")
        overrides.remove(flag)
    recipe["model_name_or_path"] = _on_volume(recipe["model_name_or_path"])
    recipe["dataset"] = [_on_volume(d) for d in recipe["dataset"]]
    recipe["output_dir"] = _on_volume(recipe["output_dir"])
    run_config = Path(VOLUME_ROOT) / "run_configs" / f"{Path(recipe['output_dir']).name}.yaml"
    run_config.parent.mkdir(parents=True, exist_ok=True)
    run_config.write_text(yaml.safe_dump(recipe, sort_keys=False))
    logs = Path(VOLUME_ROOT) / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    serve = [*VLLM_CLI, "serve", recipe["model_name_or_path"], "--port", str(VLLM_PORT), *shlex.split(SERVER_FLAGS)]
    print("+", shlex.join(serve), flush=True)  # noqa: T201
    server = subprocess.Popen(serve, env=_vllm_env("1"), cwd="/tmp")
    trainer = None
    try:
        # The trainer loads its copy while the server loads; it waits for /health up to rollout_connection_timeout.
        trainer_env = {**os.environ, **NCCL_ENV, "CUDA_VISIBLE_DEVICES": "0"}
        command = ["torchrun", "--nproc_per_node=1", "--master_port=29511", "scripts/training/grpo/environmental.py",
                   str(run_config), *overrides]  # fmt: skip
        print("+", shlex.join(command), flush=True)  # noqa: T201
        trainer = subprocess.Popen(command, env=trainer_env)
        _wait_for_server(server, 1500)
        print("== vLLM server is up", flush=True)  # noqa: T201
        while trainer.poll() is None:
            if server.poll() is not None:
                raise RuntimeError(f"vllm serve exited with {server.returncode} during training")
            time.sleep(10)
        return trainer.returncode
    finally:
        for proc in (trainer, server):
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    proc.kill()
        volume.commit()


def _score(served: str, task: str, split: str, seed: int, options: dict, out: Path) -> int:
    stem = f"{served}__{split}__seed{seed}"
    folder, context_fields, group_by = EVAL_TASKS[task]
    command = [
        "python", "scripts/environments/inference/eval_env.py",
        "--env_type", task, "--dataset", f"{VOLUME_ROOT}/{folder}/{split}.jsonl",
        "--context_fields", *(options["context_fields"] or context_fields).split(), "--group_by", group_by,
        "--base_url", f"http://localhost:{VLLM_PORT}/v1", "--api_key", "local", "--model", served,
        "--num_examples", "0", "--num_samples", str(options["num_samples"]), "--seed", str(seed),
        "--temperature", str(options["temperature"]), "--max_workers", str(options["max_workers"]),
        "--max_tokens", "2048",  # per turn; the default 32768 exceeds the 16384-token window
        "--output_path", str(out / f"{stem}.json"), "--save_trajectories", str(out / f"{stem}.jsonl"),
    ]  # fmt: skip
    print("+", shlex.join(command), flush=True)  # noqa: T201
    with open(out / f"{stem}.log", "w") as log:
        code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode
    report = (out / f"{stem}.log").read_text()
    print(f"{stem} exit {code}")  # noqa: T201
    header = f"{task} on"
    print(report[report.rfind(header) :] if header in report else report[-3000:], flush=True)  # noqa: T201
    return code


def _chat(served: str, split: str, seed: int, options: dict, out: Path) -> int:
    """One reply per prompt, kept with its finish reason and any tool call; a failed request raises."""
    stem = f"{served}__{split}__seed{seed}"
    rows = [json.loads(line) for line in Path(f"{VOLUME_ROOT}/data/general/{split}.jsonl").read_text().splitlines()]

    def reply(row: dict) -> dict:
        body = {"model": served, "messages": [{"role": "user", "content": row["prompt"]}], "seed": seed,
                "temperature": options["temperature"], "max_tokens": 1024}  # fmt: skip
        request = urllib.request.Request(f"http://localhost:{VLLM_PORT}/v1/chat/completions",
                                         data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})  # fmt: skip
        with urllib.request.urlopen(request, timeout=600) as response:
            choice = json.load(response)["choices"][0]
        message = choice["message"]
        return {**row, "content": message.get("content"), "tool_calls": message.get("tool_calls"),
                "finish_reason": choice["finish_reason"]}  # fmt: skip

    with ThreadPoolExecutor(options["max_workers"]) as pool:
        replies = list(pool.map(reply, rows))
    with open(out / f"{stem}.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in replies)
    print(f"{stem}: {len(replies)} replies", flush=True)  # noqa: T201
    return 0


@app.function(gpu="H100", cpu=16, memory=65536, timeout=4 * 3600, volumes={VOLUME_ROOT: volume},
              secrets=[modal.Secret.from_name("huggingface-secret")])  # fmt: skip
def sample(model: str, adapter: str, task: str, splits: list[str], seeds: list[int], options: dict, name: str) -> int:
    """Scores the model, and the adapter on top of it when one is given (only the adapter with options' adapter_only),
    on every split and seed of the task in turn; returns how many eval runs failed."""
    os.chdir("/workspace")
    serve = [*VLLM_CLI, "serve", _on_volume(model), "--port", str(VLLM_PORT), "--served-model-name", SERVED_NAME,
             *shlex.split(SAMPLE_FLAGS)]  # fmt: skip
    served = [SERVED_NAME]
    if adapter:
        serve += ["--enable-lora", "--max-lora-rank", "64", "--lora-modules", f"{LORA_NAME}={_on_volume(adapter)}"]
        served = [LORA_NAME] if options["adapter_only"] else [*served, LORA_NAME]
    print("+", shlex.join(serve), flush=True)  # noqa: T201
    server = subprocess.Popen(serve, env=_vllm_env("0"), cwd="/tmp")
    out = Path(VOLUME_ROOT) / "evals" / name
    try:
        _wait_for_server(server, 1500)
        out.mkdir(parents=True, exist_ok=True)
        runs = [(m, split, seed) for m in served for split in splits for seed in seeds]
        if task == "chat":
            return sum(_chat(m, split, seed, options, out) != 0 for m, split, seed in runs)
        return sum(_score(m, task, split, seed, options, out) != 0 for m, split, seed in runs)
    finally:
        server.terminate()
        try:
            server.wait(timeout=120)
        except subprocess.TimeoutExpired:
            server.kill()
        volume.commit()


@app.function(gpu="H100", cpu=16, memory=65536, timeout=3 * 3600, volumes={VOLUME_ROOT: volume})
def rerun(command: str) -> int:
    """Runs COMMAND with bash from /workspace and returns its exit code."""
    exports = " ".join(f"{k}={shlex.quote(v)}" for k, v in _vllm_env("0").items() if os.environ.get(k) != v)
    shim = Path("/usr/local/bin/vllm")
    shim.write_text(f'#!/bin/sh\ncd /tmp\nexport {exports}\nexec {shlex.join(VLLM_CLI)} "$@"\n')
    shim.chmod(0o755)
    os.chdir("/workspace")
    try:
        return subprocess.run(["bash", "-c", command]).returncode
    finally:
        volume.commit()


@app.local_entrypoint()
def main(
    action: str,
    config: str = "",
    overrides: str = "",
    adapter: str = "",
    out: str = "",
    model: str = "",
    splits: str = "",
    num_samples: int = 8,
    seeds: str = "0",
    temperature: float = 1.0,
    max_workers: int = 128,
    name: str = "",
    task: str = "design_remix",
    command: str = "",
    context_fields: str = "",
    adapter_only: bool = False,
):
    if action == "check":
        raise SystemExit(check.remote(config))
    if action == "merge":
        raise SystemExit(merge.remote(adapter, out))
    if action == "train":
        raise SystemExit(train.remote(config, shlex.split(overrides)))
    if action == "sample":
        if task not in (*EVAL_TASKS, "chat"):
            raise SystemExit(f"unknown --task {task}: {', '.join(EVAL_TASKS)} or chat")
        options = {"num_samples": num_samples, "temperature": temperature, "max_workers": max_workers,
                   "context_fields": context_fields, "adapter_only": adapter_only}  # fmt: skip
        split_list, seed_list = splits.split(","), [int(s) for s in seeds.split(",")]
        run_name = name or f"{Path(adapter or model).name}-{'-'.join(split_list)}"
        raise SystemExit(sample.remote(model, adapter, task, split_list, seed_list, options, run_name))
    if action == "rerun":
        raise SystemExit(rerun.remote(command))
    raise SystemExit(f"unknown --action {action}: check, merge, train, sample or rerun")
