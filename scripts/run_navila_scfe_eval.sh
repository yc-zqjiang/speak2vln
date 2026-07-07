#!/bin/bash
# Three-arm SCFE validation on the official NaVILA R2R evaluator.
#
# This reuses the already-built VLN-CE raw/styled/SCFE dataset variants and
# changes only the instruction text. NaVILA's R2R evaluator reads
# instruction.instruction_text directly into the VLA prompt.
#
# Required:
#   CKPT_PATH=/path/to/a8cheng/navila-llama3-8b-8f
#   NAVILA_PY=/path/to/python/in/navila-eval-env
#
# Typical:
#   NAVILA_ROOT=/home/kj/GSA_family/contribution2/third_party/NaVILA \
#   CKPT_PATH=/home/kj/datasets/navila/navila-llama3-8b-8f \
#   NAVILA_PY=/home/kj/anaconda3/envs/navila-eval/bin/python \
#   GPU_IDS=0,1,2,3 bash scripts/run_navila_scfe_eval.sh
set -euo pipefail

ROOT_DIR=${ROOT_DIR:-/home/kj/GSA_family/contribution2}
NAVILA_ROOT=${NAVILA_ROOT:-$ROOT_DIR/third_party/NaVILA}
NAVILA_EVAL_ROOT=${NAVILA_EVAL_ROOT:-$NAVILA_ROOT/evaluation}
NAVILA_PY=${NAVILA_PY:-python}
CKPT_PATH=${CKPT_PATH:?set CKPT_PATH=/path/to/a8cheng/navila-llama3-8b-8f}

SPLIT=${SPLIT:-val_unseen}
GPU_IDS=${GPU_IDS:-0,1,2,3}
EPISODE_COUNT=${EPISODE_COUNT:--1}
WORK_ROOT=${WORK_ROOT:-$ROOT_DIR/experiments/navila_scfe}
CONFIG=${CONFIG:-vlnce_baselines/config/r2r_baselines/navila.yaml}
SCENES_DIR=${SCENES_DIR:-$ROOT_DIR/third_party/VLN-CE/data/scene_datasets}

RAW_DATASET=${RAW_DATASET:-$ROOT_DIR/experiments/vlnce_scfe/R2R_VLNCE_raw}
STYLED_DATASET=${STYLED_DATASET:-$ROOT_DIR/experiments/vlnce_scfe/R2R_VLNCE_styled}
SCFE_DATASET=${SCFE_DATASET:-$ROOT_DIR/experiments/vlnce_scfe/R2R_VLNCE_scfe}

OVERWRITE=${OVERWRITE:-0}
REQUIRE_CKPT_SHARDS=${REQUIRE_CKPT_SHARDS:-1}

IFS=',' read -ra GPULIST <<< "$GPU_IDS"
LOCAL_CHUNKS=${#GPULIST[@]}
TOTAL_CHUNKS=${TOTAL_CHUNKS:-$LOCAL_CHUNKS}
CHUNK_START=${CHUNK_START:-0}

if [ ! -d "$NAVILA_EVAL_ROOT" ]; then
  echo "missing NAVILA_EVAL_ROOT: $NAVILA_EVAL_ROOT" >&2
  exit 2
fi
if [ ! -d "$CKPT_PATH" ]; then
  echo "missing CKPT_PATH directory: $CKPT_PATH" >&2
  exit 2
fi
if [ "$REQUIRE_CKPT_SHARDS" = "1" ]; then
  for rel in \
    llm/model-00001-of-00004.safetensors \
    llm/model-00002-of-00004.safetensors \
    llm/model-00003-of-00004.safetensors \
    llm/model-00004-of-00004.safetensors \
    mm_projector/model.safetensors \
    vision_tower/model.safetensors; do
    if [ ! -f "$CKPT_PATH/$rel" ]; then
      echo "incomplete CKPT_PATH, missing $rel under $CKPT_PATH" >&2
      echo "resume with: HF_HUB_ENABLE_HF_TRANSFER=1 python scripts/download_navila_ckpt.py --local-dir $CKPT_PATH" >&2
      exit 2
    fi
  done
fi
if [ ! -d "$SCENES_DIR" ]; then
  echo "missing SCENES_DIR: $SCENES_DIR" >&2
  exit 2
fi

mkdir -p "$WORK_ROOT"

run_arm() {
  local arm=$1
  local dataset_root=$2
  local results_dir="$WORK_ROOT/results_$arm"

  if [ ! -f "$dataset_root/$SPLIT/$SPLIT.json.gz" ]; then
    echo "missing dataset for $arm: $dataset_root/$SPLIT/$SPLIT.json.gz" >&2
    exit 2
  fi
  if [ ! -f "$dataset_root/$SPLIT/${SPLIT}_gt.json.gz" ]; then
    echo "missing GT for $arm: $dataset_root/$SPLIT/${SPLIT}_gt.json.gz" >&2
    exit 2
  fi

  if [ "$OVERWRITE" = "1" ]; then
    rm -rf "$results_dir"
  fi
  mkdir -p "$results_dir/logs"

  echo "== NaVILA eval: $arm =="
  (
    cd "$NAVILA_EVAL_ROOT"
    for local_idx in "${!GPULIST[@]}"; do
      local chunk_idx=$((CHUNK_START + local_idx))
      local gpu=${GPULIST[$local_idx]}
      local log_file="$results_dir/logs/chunk_${TOTAL_CHUNKS}-${chunk_idx}.log"
      echo "arm=$arm total_chunks=$TOTAL_CHUNKS chunk_idx=$chunk_idx gpu=$gpu log=$log_file"
      CUDA_VISIBLE_DEVICES=$gpu "$NAVILA_PY" run.py \
        --exp-config "$CONFIG" \
        --run-type eval \
        --num-chunks "$TOTAL_CHUNKS" \
        --chunk-idx "$chunk_idx" \
        EVAL_CKPT_PATH_DIR "$CKPT_PATH" \
        RESULTS_DIR "$results_dir" \
        EVAL.SPLIT "$SPLIT" \
        EVAL.EPISODE_COUNT "$EPISODE_COUNT" \
        TASK_CONFIG.DATASET.DATA_PATH "$dataset_root/{split}/{split}.json.gz" \
        TASK_CONFIG.TASK.NDTW.GT_PATH "$dataset_root/{split}/{split}_gt.json.gz" \
        TASK_CONFIG.DATASET.SCENES_DIR "$SCENES_DIR" \
        TASK_CONFIG.SIMULATOR.HABITAT_SIM_V0.GPU_DEVICE_ID 0 \
        SIMULATOR_GPU_IDS "[0]" \
        TORCH_GPU_ID 0 \
        VIDEO_OPTION "[]" \
        LOG_FILE "$log_file" &
    done
    wait
  )
}

run_arm raw "$RAW_DATASET"
run_arm styled "$STYLED_DATASET"
run_arm scfe "$SCFE_DATASET"

"$NAVILA_PY" "$ROOT_DIR/scripts/navila_eval_summary.py" \
  --raw "$WORK_ROOT/results_raw" \
  --styled "$WORK_ROOT/results_styled" \
  --scfe "$WORK_ROOT/results_scfe" \
  --total-chunks "$TOTAL_CHUNKS" \
  --split "$SPLIT" \
  | tee "$WORK_ROOT/summary.txt"

echo "summary: $WORK_ROOT/summary.txt"
