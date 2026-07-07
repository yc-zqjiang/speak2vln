#!/bin/bash
# Run NaVILA bridge evaluation on NavIE-v2 VLN-CE dataset variants.
set -euo pipefail

ROOT_DIR=${ROOT_DIR:-/home/kj/GSA_family/contribution2}
VLNCE_ROOT=${VLNCE_ROOT:-$ROOT_DIR/third_party/VLN-CE}
NAVILA_ROOT=${NAVILA_ROOT:-$ROOT_DIR/third_party/NaVILA}
VENV_PY=${VENV_PY:-/home/kj/anaconda3/envs/vlnce/bin/python}
ACTOR_PY=${ACTOR_PY:-/home/kj/anaconda3/envs/gsavln/bin/python}
CKPT_PATH=${CKPT_PATH:?set CKPT_PATH=/home/kj/datasets/navila/navila-llama3-8b-8f}

SPLIT=${SPLIT:-val_unseen}
PREFIX=${PREFIX:-navie_vla}
PROFILE=${PROFILE:-vla}
NUM_ENHANCED=${NUM_ENHANCED:-4}
EPISODE_LIMIT=${EPISODE_LIMIT:-0}
PREPARE=${PREPARE:-1}
OVERWRITE=${OVERWRITE:-0}
GPU_IDS=${GPU_IDS:-0}
TOTAL_CHUNKS=${TOTAL_CHUNKS:-1}
EPISODE_COUNT=${EPISODE_COUNT:--1}
PORT_BASE=${PORT_BASE:-8765}

DATASET_WORK_ROOT=${DATASET_WORK_ROOT:-$ROOT_DIR/experiments/navie_vlnce}
WORK_ROOT=${WORK_ROOT:-$ROOT_DIR/experiments/navila_navie_bridge}
SRC_DATASET_ROOT=${SRC_DATASET_ROOT:-$VLNCE_ROOT/data/datasets/R2R_VLNCE_v1-3_preprocessed}
SCENES_DIR=${SCENES_DIR:-$VLNCE_ROOT/data/scene_datasets}

export NO_PROXY="${NO_PROXY:+$NO_PROXY,}127.0.0.1,localhost"
export no_proxy="${no_proxy:+$no_proxy,}127.0.0.1,localhost"

if [ "$PREPARE" = "1" ]; then
  ROOT_DIR="$ROOT_DIR" VLNCE_ROOT="$VLNCE_ROOT" PY_BIN="$ACTOR_PY" \
    SPLIT="$SPLIT" SRC_DATASET_ROOT="$SRC_DATASET_ROOT" WORK_ROOT="$DATASET_WORK_ROOT" \
    PREFIX="$PREFIX" PROFILE="$PROFILE" NUM_ENHANCED="$NUM_ENHANCED" EPISODE_LIMIT="$EPISODE_LIMIT" \
    bash "$ROOT_DIR/scripts/run_navie_vlnce_prepare.sh"
fi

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

ARM_INDEX="$DATASET_WORK_ROOT/${PREFIX}_arms.tsv"
if [ ! -f "$ARM_INDEX" ]; then
  echo "missing arm index: $ARM_INDEX" >&2
  exit 2
fi
if [ -n "${ARMS:-}" ]; then
  read -ra ARM_LIST <<< "$ARMS"
else
  ARM_LIST=()
  while IFS=$'\t' read -r arm _rest; do
    ARM_LIST+=("$arm")
  done < "$ARM_INDEX"
fi
RAW_ARM=${RAW_ARM:-${PREFIX}_c00}

IFS=',' read -ra GPULIST <<< "$GPU_IDS"
mkdir -p "$WORK_ROOT/logs"

arm_complete() {
  local arm=$1
  local arm_dir="$WORK_ROOT/results_$arm"
  for idx in "${!GPULIST[@]}"; do
    if [ ! -f "$arm_dir/${SPLIT}_${TOTAL_CHUNKS}-${idx}.json" ]; then
      return 1
    fi
  done
  return 0
}

NEED_ACTORS=0
for arm in "${ARM_LIST[@]}"; do
  if [ "$OVERWRITE" = "1" ] || ! arm_complete "$arm"; then
    NEED_ACTORS=1
  fi
done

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
  echo "starting NaVILA actor gpu=$gpu port=$port"
  CUDA_VISIBLE_DEVICES=$gpu "$ACTOR_PY" "$ROOT_DIR/scripts/navila_action_server.py" \
    --navila-root "$NAVILA_ROOT" \
    --checkpoint "$CKPT_PATH" \
    --port "$port" \
    >"$log_file" 2>&1 &
  PIDS+=("$!")
}

if [ "$NEED_ACTORS" = "1" ]; then
  for idx in "${!GPULIST[@]}"; do
    start_actor "${GPULIST[$idx]}" "$((PORT_BASE + idx))"
  done
else
  echo "all requested arms already have chunk outputs; skipping actor startup"
fi

run_arm() {
  local arm=$1
  local dataset_root="$DATASET_WORK_ROOT/R2R_VLNCE_${arm}"
  local arm_dir="$WORK_ROOT/results_$arm"
  if [ ! -f "$dataset_root/$SPLIT/${SPLIT}.json.gz" ]; then
    echo "missing dataset for arm=$arm: $dataset_root" >&2
    exit 2
  fi
  if [ "$OVERWRITE" != "1" ] && arm_complete "$arm"; then
    echo "== skip NaVILA arm=$arm, existing chunks complete =="
    return
  fi
  if [ "$OVERWRITE" = "1" ]; then
    rm -rf "$arm_dir"
  fi
  mkdir -p "$arm_dir"
  echo "== NaVILA bridge eval arm=$arm =="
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

for arm in "${ARM_LIST[@]}"; do
  run_arm "$arm"
done

SUMMARY_ARGS=(
  "$ROOT_DIR/scripts/navie_vln_family_summary.py"
  --raw "$WORK_ROOT/results_${RAW_ARM}"
  --raw-name "$RAW_ARM"
  --split "$SPLIT"
  --total-chunks "$TOTAL_CHUNKS"
  --mode bridge
  --metrics success spl ndtw distance_to_goal oracle_success
)
for arm in "${ARM_LIST[@]}"; do
  if [ "$arm" != "$RAW_ARM" ]; then
    SUMMARY_ARGS+=(--arm "$arm=$WORK_ROOT/results_${arm}")
  fi
done

"$ACTOR_PY" "${SUMMARY_ARGS[@]}" | tee "$WORK_ROOT/${PREFIX}_summary.txt"
echo "summary: $WORK_ROOT/${PREFIX}_summary.txt"
