#!/usr/bin/env bash
# The submission's eval_command: score one model on design remix, in Halo's image, from the repository root.
#
#   bash competition/eval_design_remix.sh MODEL [SEED]
#
# MODEL is a Hugging Face id or a local directory of a full checkpoint: the base model
# mistralai/Ministral-3-8B-Instruct-2512-BF16, or ours. Both are served under the one name "policy" with the same
# flags, and every request carries a seed derived from SEED, the row, the sample and the turn (eval_env.py --seed).
# Without BASE_URL the script starts `vllm serve` for MODEL and stops it at the end; with BASE_URL it scores a server
# already running, started with SERVE_FLAGS below and --served-model-name policy.
#
# Settings (environment variables, defaults in brackets):
#   DATA         Hugging Face dataset id or local directory holding <split>.jsonl [picuti-nckh/halo-design-remix]
#   SPLITS       splits to score [test test_long]; the dataset also holds seed1_test and seed1_test_long, the same
#                designs with rows drawn from generator seed 1
#   SAMPLES      episodes per row [4]    TEMPERATURE [0.7]    MAX_WORKERS [128]
#   OUT          results folder [${HALO_DATA_ROOT:-/tmp}/eval_design_remix/<model>/seed<SEED>]
#   VLLM         the vLLM command [vllm]    PORT [8000]    SERVER_WAIT seconds [1800]
#
# Prints Halo's report per split and writes $OUT/summary.json. The headline is mean_reward on test.
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL=${1:?usage: bash competition/eval_design_remix.sh MODEL [SEED]}
SEED=${2:-0}
DATA=${DATA:-picuti-nckh/halo-design-remix}
SPLITS=${SPLITS:-test test_long}
PORT=${PORT:-8000}
OUT=${OUT:-${HALO_DATA_ROOT:-/tmp}/eval_design_remix/$(basename "$MODEL")/seed$SEED}
# Ministral 3 starts its llama-4 query scale at 16,384 positions and vLLM's HF route applies none, so the window stays
# below it. Eight API server processes lift the one-process cap of about 6 requests a second; they change no output.
SERVE_FLAGS=(--config-format hf --load-format hf --tokenizer-mode hf --max-model-len 16384 --gpu-memory-utilization 0.9
  --enable-prefix-caching --enable-auto-tool-choice --tool-call-parser mistral --api-server-count 8)
mkdir -p "$OUT"

if [[ -d "$DATA" ]]; then
  DATA_DIR=$DATA
else
  DATA_DIR=$OUT/data
  allow=()
  for split in $SPLITS; do allow+=("$split.jsonl"); done
  python -c 'import sys; from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], repo_type="dataset", local_dir=sys.argv[2], allow_patterns=sys.argv[3:])' \
    "$DATA" "$DATA_DIR" "${allow[@]}"
fi

if [[ -z "${BASE_URL:-}" ]]; then
  ${VLLM:-vllm} serve "$MODEL" --port "$PORT" --served-model-name policy "${SERVE_FLAGS[@]}" > "$OUT/server.log" 2>&1 &
  SERVER=$!
  trap 'kill $SERVER 2>/dev/null; wait $SERVER 2>/dev/null || true' EXIT
  for ((waited = 0; ; waited += 5)); do
    curl -sf "http://127.0.0.1:$PORT/health" > /dev/null && break
    kill -0 $SERVER 2>/dev/null || { tail -20 "$OUT/server.log"; echo "vLLM exited; see $OUT/server.log" >&2; exit 1; }
    ((waited < ${SERVER_WAIT:-1800})) || { echo "vLLM not healthy after ${SERVER_WAIT:-1800}s" >&2; exit 1; }
    sleep 5
  done
  BASE_URL=http://127.0.0.1:$PORT/v1
fi

for split in $SPLITS; do
  # --max_tokens caps each turn: the runner's default of 32,768 is past the served window.
  python scripts/environments/inference/eval_env.py --env_type design_remix --dataset "$DATA_DIR/$split.jsonl" \
    --context_fields design expected budget --group_by op --base_url "$BASE_URL" --api_key local --model policy \
    --num_examples 0 --num_samples "${SAMPLES:-4}" --seed "$SEED" --temperature "${TEMPERATURE:-0.7}" \
    --max_workers "${MAX_WORKERS:-128}" --max_tokens 2048 \
    --output_path "$OUT/$split.json" --save_trajectories "$OUT/$split.jsonl" > "$OUT/$split.log" 2>&1 \
    || { tail -20 "$OUT/$split.log"; echo "eval failed on $split; see $OUT/$split.log" >&2; exit 1; }
  sed -n '/^design_remix on/,$p' "$OUT/$split.log"
done

python - "$OUT" "$MODEL" "$SEED" $SPLITS <<'EOF'
import json, re, sys
out, model, seed, splits = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4:]
summary = {"model": model, "seed": seed, "splits": {}}
for split in splits:
    log = open(f"{out}/{split}.log").read()
    line = re.findall(r"^overall: (.*)$", log, re.M)[-1]
    summary["splits"][split] = {k: float(v) if "." in v or v == "nan" else int(v)
                                for k, v in re.findall(r"(\w+@?\d*)=(\S+)", line)}
json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)
print(" ".join(f"{s} mean_reward={summary['splits'][s]['mean_reward']:.3f}" for s in splits),
      f"model={model} seed={seed} -> {out}/summary.json")
EOF
