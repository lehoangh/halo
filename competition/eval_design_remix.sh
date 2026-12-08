#!/usr/bin/env bash
# The submission's eval_command: score one model on design remix, in Halo's image, from the repository root.
#
#   bash competition/eval_design_remix.sh MODEL [SEED]
#
# MODEL is a Hugging Face id or a local directory of a full checkpoint: the base model
# mistralai/Ministral-3-8B-Instruct-2512-BF16, or ours. Both are served under one name with the same flags, and every
# request carries a seed derived from SEED, the row, the sample and the turn (eval_env.py --seed).
#
# vLLM serves the model, and Halo's training image does not hold it. With `vllm` on PATH the script starts the server
# for MODEL and stops it at the end. Otherwise start it from Halo's vLLM image on the same node and pass its address;
# the script prints this command when it finds no vllm:
#
#   docker run -d --gpus all --ipc host --network host public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 MODEL \
#     --port 8000 --served-model-name policy --config-format hf --load-format hf --tokenizer-mode hf \
#     --max-model-len 16384 --gpu-memory-utilization 0.9 --enable-prefix-caching --enable-auto-tool-choice \
#     --tool-call-parser mistral --api-server-count 8
#   BASE_URL=http://127.0.0.1:8000/v1 bash competition/eval_design_remix.sh MODEL [SEED]
#
# Without --tool-call-parser mistral no tool call is read and both models score near 0. The script refuses a server
# that does not serve the name or whose window is not 16,384 tokens.
#
# Settings (environment variables, defaults in brackets):
#   DATA         Hugging Face dataset id or local directory holding <split>.jsonl [picuti-nckh/halo-design-remix]
#   SPLITS       splits to score [test test_long]; the dataset also holds seed1_test and seed1_test_long, the same
#                designs with rows drawn from generator seed 1
#   SAMPLES      episodes per row [4]    TEMPERATURE [0.7]    MAX_WORKERS [128]
#   OUT          results folder [${HALO_DATA_ROOT:-/tmp}/eval_design_remix/<model>/seed<SEED>]
#   BASE_URL     a running server's /v1 address; unset, the script starts one [unset]
#   SERVED_NAME  the model name the server serves [policy]
#   VLLM         the vLLM program [vllm]    PORT [8000]    SERVER_WAIT seconds [1800]
#
# Prints Halo's report per split and writes $OUT/summary.json. The headline is mean_reward on test.
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL=${1:?usage: bash competition/eval_design_remix.sh MODEL [SEED]}
SEED=${2:-0}
DATA=${DATA:-picuti-nckh/halo-design-remix}
SPLITS=${SPLITS:-test test_long}
PORT=${PORT:-8000}
NAME=${SERVED_NAME:-policy}
VLLM_IMAGE=public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0
PY=$(command -v python || command -v python3)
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
  "$PY" -c 'import sys; from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], repo_type="dataset", local_dir=sys.argv[2], allow_patterns=sys.argv[3:])' \
    "$DATA" "$DATA_DIR" "${allow[@]}"
fi

if [[ -z "${BASE_URL:-}" ]]; then
  if ! command -v "${VLLM:-vllm}" > /dev/null; then
    echo "No vllm on PATH. Start the server from Halo's vLLM image on this node, then run the script again:" >&2
    echo "  docker run -d --gpus all --ipc host --network host $VLLM_IMAGE $MODEL --port $PORT --served-model-name $NAME ${SERVE_FLAGS[*]}" >&2
    echo "  BASE_URL=http://127.0.0.1:$PORT/v1 bash competition/eval_design_remix.sh $MODEL $SEED" >&2
    exit 2
  fi
  "${VLLM:-vllm}" serve "$MODEL" --port "$PORT" --served-model-name "$NAME" "${SERVE_FLAGS[@]}" > "$OUT/server.log" 2>&1 &
  SERVER=$!
  trap 'kill $SERVER 2>/dev/null; wait $SERVER 2>/dev/null || true' EXIT
  BASE_URL=http://127.0.0.1:$PORT/v1
fi
# Wait for the server, whoever started it: a model takes minutes to load.
for ((waited = 0; ; waited += 5)); do
  MODELS=$(curl -sf "$BASE_URL/models") && break
  [[ -z "${SERVER:-}" ]] || kill -0 "$SERVER" 2> /dev/null \
    || { tail -20 "$OUT/server.log"; echo "vLLM exited; see $OUT/server.log" >&2; exit 1; }
  ((waited < ${SERVER_WAIT:-1800})) || { echo "no server answered at $BASE_URL within ${SERVER_WAIT:-1800}s" >&2; exit 1; }
  sleep 5
done
# A server started some other way has to serve NAME with the 16,384-token window of SERVE_FLAGS.
"$PY" -c 'import json, sys
served = {m["id"]: m.get("max_model_len") for m in json.loads(sys.argv[2])["data"]}
name = sys.argv[1]
if name not in served:
    sys.exit(f"the server serves {sorted(served)}, not {name}: start it with --served-model-name {name} or set SERVED_NAME")
if served[name] not in (None, 16384):
    sys.exit(f"the server window is {served[name]} tokens, not 16384: start it with --max-model-len 16384")' "$NAME" "$MODELS"

for split in $SPLITS; do
  # --max_tokens caps each turn: the runner's default of 32,768 is past the served window.
  "$PY" scripts/environments/inference/eval_env.py --env_type design_remix --dataset "$DATA_DIR/$split.jsonl" \
    --context_fields design expected budget --group_by op --base_url "$BASE_URL" --api_key local --model "$NAME" \
    --num_examples 0 --num_samples "${SAMPLES:-4}" --seed "$SEED" --temperature "${TEMPERATURE:-0.7}" \
    --max_workers "${MAX_WORKERS:-128}" --max_tokens 2048 \
    --output_path "$OUT/$split.json" --save_trajectories "$OUT/$split.jsonl" > "$OUT/$split.log" 2>&1 \
    || { tail -20 "$OUT/$split.log"; echo "eval failed on $split; see $OUT/$split.log" >&2; exit 1; }
  sed -n '/^design_remix on/,$p' "$OUT/$split.log"
done

"$PY" - "$OUT" "$MODEL" "$SEED" $SPLITS <<'EOF'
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
