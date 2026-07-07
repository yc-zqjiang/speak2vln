#!/bin/bash
# Run NaVILA SCFE validation with a split Habitat/VLA environment:
# - Habitat simulation runs in the known-working Python 3.6 `vlnce` env.
# - NaVILA VLA inference runs in a modern CUDA env such as `gsavln`.
set -euo pipefail

ROOT_DIR=${ROOT_DIR:-/home/kj/GSA_family/contribution3}
VLNCE_ROOT=${VLNCE_ROOT:-$ROOT_DIR/third_party/VLN-CE}
NAVILA_ROOT=${NAVILA_ROOT:-$ROOT_DIR/third_party/NaVILA}
VENV_PY=${VENV_PY:-/home/kj/anaconda3/envs/vlnce/bin/python}
ACTOR_PY=${ACTOR_PY:-/home/kj/anaconda3/envs/gsavln/bin/python}
CKPT_PATH=${CKPT_PATH:?set CKPT_PATH=/home/kj/datasets/navila/navila-llama3-8b-8f}

SPLIT=${SPLIT:-val_unseen}
GPU_IDS=${GPU_IDS:-0}
TOTAL_CHUNKS=${TOTAL_CHUNKS:-1}
EPISODE_COUNT=${EPISODE_COUNT:--1}
WORK_ROOT=${WORK_ROOT:-$ROOT_DIR/experiments/navila_scfe_bridge}
SCENES_DIR=${SCENES_DIR:-$VLNCE_ROOT/data/scene_datasets}
PORT_BASE=${PORT_BASE:-8765}
OVERWRITE=${OVERWRITE:-0}

export NO_PROXY="${NO_PROXY:+$NO_PROXY,}127.0.0.1,localhost"
export no_proxy="${no_proxy:+$no_proxy,}127.0.0.1,localhost"

RAW_DATASET=${RAW_DATASET:-$ROOT_DIR/experiments/vlnce_scfe/R2R_VLNCE_raw}
STYLED_DATASET=${STYLED_DATASET:-$ROOT_DIR/experiments/vlnce_scfe/R2R_VLNCE_styled}
SCFE_DATASET=${SCFE_DATASET:-$ROOT_DIR/experiments/vlnce_scfe/R2R_VLNCE_scfe}

for rel in \
  llm/model-00001-of-00004.safetensors \
  llm/model-00002-of-00004.safetensors \
  llm/model-00003-of-00004.safetensors \
  llm/model-00004-of-00004.safetensors \
  mm_projector/model.safetensors \
  vision_tower/model.safetensors; do
  if [ ! -f "$CKPT_PATH/$rel" ]; then
    echo "incomplete CKPT_PATH, missing $rel under $CKPT_PATH" >&2
    exit 2
  fi
done

IFS=',' read -ra GPULIST <<< "$GPU_IDS"
mkdir -p "$WORK_ROOT/logs"

PIDS=()
cleanup() {
  for pid in "${PIDS[@]:-}"; do
    kill "$pid" 2>/dev/null || true
  done
}
trap cleanup EXIT

start_actor() {
  local gpu=$1
  local port=$2
  local log_file="$WORK_ROOT/logs/actor_gpu${gpu}_port${port}.log"
  echo "starting actor gpu=$gpu port=$port"
  CUDA_VISIBLE_DEVICES=$gpu "$ACTOR_PY" "$ROOT_DIR/scripts/navila_action_server.py" \
    --navila-root "$NAVILA_ROOT" \
    --checkpoint "$CKPT_PATH" \
    --port "$port" \
    >"$log_file" 2>&1 &
  PIDS+=("$!")
}

for idx in "${!GPULIST[@]}"; do
  start_actor "${GPULIST[$idx]}" "$((PORT_BASE + idx))"
done

run_arm() {
  local arm=$1
  local dataset_root=$2
  local arm_dir="$WORK_ROOT/results_$arm"
  if [ "$OVERWRITE" = "1" ]; then
    rm -rf "$arm_dir"
  fi
  mkdir -p "$arm_dir"
  echo "== bridge eval arm=$arm =="
  local bridge_pids=()
  for idx in "${!GPULIST[@]}"; do
    local gpu=${GPULIST[$idx]}
    local port=$((PORT_BASE + idx))
    local out="$arm_dir/${SPLIT}_${TOTAL_CHUNKS}-${idx}.json"
    local log="$WORK_ROOT/logs/${arm}_${TOTAL_CHUNKS}-${idx}.log"
    CUDA_VISIBLE_DEVICES=$gpu PYTHONPATH="$VLNCE_ROOT" "$VENV_PY" "$ROOT_DIR/scripts/navila_bridge_eval.py" \
      --vlnce-root "$VLNCE_ROOT" \
      --split "$SPLIT" \
      --dataset-root "$dataset_root" \
      --scenes-dir "$SCENES_DIR" \
      --output "$out" \
      --action-url "http://127.0.0.1:${port}/act" \
      --health-url "http://127.0.0.1:${port}/health" \
      --total-chunks "$TOTAL_CHUNKS" \
      --chunk-idx "$idx" \
      --episode-count "$EPISODE_COUNT" \
      --sim-gpu-id 0 \
      >"$log" 2>&1 &
    bridge_pids+=("$!")
  done
  for pid in "${bridge_pids[@]}"; do
    wait "$pid"
  done
}

run_arm raw "$RAW_DATASET"
run_arm styled "$STYLED_DATASET"
run_arm scfe "$SCFE_DATASET"

"$ACTOR_PY" "$ROOT_DIR/scripts/navila_eval_summary.py" \
  --raw "$WORK_ROOT/results_raw" \
  --styled "$WORK_ROOT/results_styled" \
  --scfe "$WORK_ROOT/results_scfe" \
  --total-chunks "$TOTAL_CHUNKS" \
  --split "$SPLIT" \
  | tee "$WORK_ROOT/summary.txt"

echo "summary: $WORK_ROOT/summary.txt"
