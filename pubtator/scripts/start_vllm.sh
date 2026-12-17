#!/usr/bin/env bash
# Start one vLLM server in the background and wait until it answers.
#   bash scripts/start_vllm.sh <served model name> <gpu or gpus, e.g. 0 or 0,1> <port> [max_num_seqs] [extra vllm args...]
# Weights are read from models/<name>, where <name> is the last part of "hf_repo" in the checker's
# model_profiles/<served model name>.json; "server_args" from that file are passed to vLLM.
# gpt-oss has no profile file and needs none.   Stop with: bash scripts/stop_vllm.sh <port>
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
SERVED=$1; GPU=$2; PORT=$3; SEQS=${4:-512}; shift $(( $# < 4 ? $# : 4 ))
PROFILE=$CHECKER_DIR/model_profiles/$SERVED.json
if [ -f "$PROFILE" ]; then
  WEIGHTS=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['hf_repo'].split('/')[-1])" "$PROFILE")
  mapfile -t ARGS < <(python -c "import json,sys; print('\n'.join(json.load(open(sys.argv[1])).get('server_args', [])))" "$PROFILE")
else
  WEIGHTS=${SERVED%-vllm}; ARGS=(--enable-prefix-caching)
fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=8
if curl -s "http://127.0.0.1:$PORT/health" >/dev/null; then echo "port $PORT already in use"; exit 1; fi
mkdir -p logs/vllm
LOG=logs/vllm/${SERVED}_gpu${GPU/,/-}_port${PORT}.log
nohup vllm serve "models/$WEIGHTS" --served-model-name "$SERVED" --host 127.0.0.1 --port "$PORT" \
  --max-model-len 32768 --gpu-memory-utilization 0.92 --max-num-seqs "$SEQS" --seed 0 \
  ${ARGS[@]+"${ARGS[@]}"} "$@" > "$LOG" 2>&1 &
echo $! > "logs/vllm/port${PORT}.pid"
for _ in $(seq 240); do
  curl -s "http://127.0.0.1:$PORT/health" >/dev/null && { echo "$SERVED ready on port $PORT"; exit 0; }
  kill -0 "$(cat logs/vllm/port${PORT}.pid)" 2>/dev/null || { echo "server died"; tail -30 "$LOG"; exit 1; }
  sleep 5
done
echo "timed out"; exit 1
