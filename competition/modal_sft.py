"""Run a Halo SFT recipe on one Modal GPU, in Halo's Hopper 1.3.0 image with this checkout's code at /workspace.

    modal volume put halo-runs data/design_remix/v1.1/sft_train.jsonl /data/design_remix/v1.1/sft_train.jsonl
    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run competition/modal_sft.py \
        --config examples/sft/ministral3/ministral3-8b-design-remix-lora.yaml [--gpu H200] [--overrides "--max_steps=10"]

A dataset entry under data/, a model under checkpoints/ and output_dir resolve on the halo-runs volume, so the data and the checkpoint outlive the
container. The Hugging Face token comes from the huggingface-secret Modal secret.
"""

import os
import shlex
import subprocess
from pathlib import Path

import modal

VOLUME_ROOT = "/mnt/halo"

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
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
app = modal.App("halo-sft", image=image)

with image.imports():
    import yaml


def _on_volume(path: str) -> str:
    return path if path.startswith("/") else f"{VOLUME_ROOT}/{path}"


@app.function(
    gpu="H100",
    cpu=8,
    memory=65536,
    timeout=6 * 3600,
    volumes={VOLUME_ROOT: volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def train(config: str, overrides: list[str]) -> int:
    os.chdir("/workspace")
    recipe = yaml.safe_load(Path(config).read_text())
    # An output_dir override moves into the run config, so it lands on the volume like the recipe's own.
    for flag in [o for o in overrides if o.startswith("--output_dir=")]:
        recipe["output_dir"] = flag.removeprefix("--output_dir=")
        overrides.remove(flag)
    recipe["dataset"] = [_on_volume(d) if d.startswith("data/") else d for d in recipe["dataset"]]
    if recipe["model_name_or_path"].startswith("checkpoints/"):  # a merged checkpoint of an earlier run
        recipe["model_name_or_path"] = _on_volume(recipe["model_name_or_path"])
    recipe["output_dir"] = _on_volume(recipe["output_dir"])
    # Beside output_dir, not in it: training refuses an output_dir that is not empty.
    run_config = Path(VOLUME_ROOT) / "run_configs" / f"{Path(recipe['output_dir']).name}.yaml"
    run_config.parent.mkdir(parents=True, exist_ok=True)
    run_config.write_text(yaml.safe_dump(recipe, sort_keys=False))
    command = ["python", "scripts/training/sft.py", str(run_config), *overrides]
    print("+", shlex.join(command), flush=True)  # noqa: T201
    code = subprocess.run(command).returncode
    volume.commit()
    return code


@app.local_entrypoint()
def main(config: str, gpu: str = "H100", overrides: str = ""):
    raise SystemExit(train.with_options(gpu=gpu).remote(config, shlex.split(overrides)))
