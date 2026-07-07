#!/bin/bash
# Three-arm SCFE validation on the official open-source Uni-NaVid model.
#
# Habitat runs in the known-working VLN-CE environment. Uni-NaVid inference runs
# in a modern CUDA/PyTorch environment as a local action server. The Uni-NaVid
# checkpoint is frozen; the only per-arm change is instruction text.
set -euo pipefail

ROOT_DIR=${ROOT_DIR:-/home/kj/GSA_family/contribution2}
NAVID_VLNCE_ROOT=${NAVID_VLNCE_ROOT:-$ROOT_DIR/third_party/NaVid-VLN-CE}
UNINAVID_ROOT=${UNINAVID_ROOT:-$ROOT_DIR/third_party/Uni-NaVid}
VENV_PY=${VENV_PY:-/home/kj/anaconda3/envs/vlnce/bin/python}
ACTOR_PY=${ACTOR_PY:-/home/kj/anaconda3/envs/magicdrive/bin/python}
MODEL_PATH=${MODEL_PATH:-/home/kj/datasets/uninavid/uninavid-7b-full-224-video-fps-1-grid-2}
EVA_CKPT=${EVA_CKPT:-/home/kj/datasets/uninavid/eva_vit_g.pth}

SPLIT=${SPLIT:-val_unseen}
GPU_IDS=${GPU_IDS:-0}
TOTAL_CHUNKS=${TOTAL_CHUNKS:-1}
EPISODE_COUNT=${EPISODE_COUNT:--1}
WORK_ROOT=${WORK_ROOT:-$ROOT_DIR/experiments/uninavid_scfe}
SCENES_DIR=${SCENES_DIR:-$ROOT_DIR/third_party/VLN-CE/data/scene_datasets}
PORT_BASE=${PORT_BASE:-8865}
OVERWRITE=${OVERWRITE:-0}

RAW_DATASET=${RAW_DATASET:-$ROOT_DIR/experiments/vlnce_scfe/R2R_VLNCE_raw}
STYLED_DATASET=${STYLED_DATASET:-$ROOT_DIR/experiments/vlnce_scfe/R2R_VLNCE_styled}
SCFE_DATASET=${SCFE_DATASET:-$ROOT_DIR/experiments/vlnce_scfe/R2R_VLNCE_scfe}

export NO_PROXY="${NO_PROXY:+$NO_PROXY,}127.0.0.1,localhost"
export no_proxy="${no_proxy:+$no_proxy,}127.0.0.1,localhost"

if [ ! -d "$NAVID_VLNCE_ROOT" ]; then
  echo "missing NAVID_VLNCE_ROOT: $NAVID_VLNCE_ROOT" >&2
  exit 2
fi
if [ ! -d "$UNINAVID_ROOT/uninavid" ]; then
  echo "missing Uni-NaVid package: $UNINAVID_ROOT/uninavid" >&2
  exit 2
fi
if [ ! -d "$MODEL_PATH" ]; then
  echo "missing MODEL_PATH: $MODEL_PATH" >&2
  echo "download with: HF_HUB_ENABLE_HF_TRANSFER=1 python scripts/download_uninavid_ckpt.py --local-dir $MODEL_PATH" >&2
  exit 2
fi
for rel in config.json pytorch_model-00001-of-00002.bin pytorch_model-00002-of-00002.bin tokenizer.model; do
  if [ ! -f "$MODEL_PATH/$rel" ]; then
    echo "incomplete MODEL_PATH, missing $rel under $MODEL_PATH" >&2
    exit 2
  fi
done
declare -A EXPECTED_MODEL_BYTES=(
  [pytorch_model-00001-of-00002.bin]=9976680638
  [pytorch_model-00002-of-00002.bin]=5517439390
)
for rel in "${!EXPECTED_MODEL_BYTES[@]}"; do
  if [ -f "$MODEL_PATH/$rel.aria2" ]; then
    echo "incomplete MODEL_PATH, aria2 download still in progress: $MODEL_PATH/$rel.aria2" >&2
    exit 2
  fi
  actual_bytes=$(stat -c '%s' "$MODEL_PATH/$rel")
  if [ "$actual_bytes" != "${EXPECTED_MODEL_BYTES[$rel]}" ]; then
    echo "incomplete MODEL_PATH, $rel has $actual_bytes bytes; expected ${EXPECTED_MODEL_BYTES[$rel]}" >&2
    exit 2
  fi
done
if [ ! -f "$EVA_CKPT" ]; then
  echo "missing EVA_CKPT: $EVA_CKPT" >&2
  echo "download from: https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/BLIP2/eva_vit_g.pth" >&2
  exit 2
fi
if [ -f "$EVA_CKPT.aria2" ]; then
  echo "incomplete EVA_CKPT, aria2 download still in progress: $EVA_CKPT.aria2" >&2
  exit 2
fi

mkdir -p "$NAVID_VLNCE_ROOT/model_zoo"
if [ ! -e "$NAVID_VLNCE_ROOT/model_zoo/eva_vit_g.pth" ]; then
  ln -s "$EVA_CKPT" "$NAVID_VLNCE_ROOT/model_zoo/eva_vit_g.pth"
fi
mkdir -p "$UNINAVID_ROOT/model_zoo"
if [ ! -e "$UNINAVID_ROOT/model_zoo/eva_vit_g.pth" ]; then
  ln -s "$EVA_CKPT" "$UNINAVID_ROOT/model_zoo/eva_vit_g.pth"
fi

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
  echo "starting Uni-NaVid actor gpu=$gpu port=$port"
  CUDA_VISIBLE_DEVICES=$gpu PYTHONPATH="$UNINAVID_ROOT" "$ACTOR_PY" "$ROOT_DIR/scripts/uninavid_action_server.py" \
    --uninavid-root "$UNINAVID_ROOT" \
    --checkpoint "$MODEL_PATH" \
    --workdir "$UNINAVID_ROOT" \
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
  echo "== Uni-NaVid bridge eval arm=$arm =="
  local bridge_pids=()
  for idx in "${!GPULIST[@]}"; do
    local gpu=${GPULIST[$idx]}
    local port=$((PORT_BASE + idx))
    local out="$arm_dir/${SPLIT}_${TOTAL_CHUNKS}-${idx}.json"
    local log="$WORK_ROOT/logs/${arm}_${TOTAL_CHUNKS}-${idx}.log"
    CUDA_VISIBLE_DEVICES=$gpu PYTHONPATH="$NAVID_VLNCE_ROOT" "$VENV_PY" "$ROOT_DIR/scripts/uninavid_bridge_eval.py" \
      --navid-vlnce-root "$NAVID_VLNCE_ROOT" \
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

"$ACTOR_PY" "$ROOT_DIR/scripts/uninavid_eval_summary.py" \
  --raw "$WORK_ROOT/results_raw" \
  --styled "$WORK_ROOT/results_styled" \
  --scfe "$WORK_ROOT/results_scfe" \
  --total-chunks "$TOTAL_CHUNKS" \
  --split "$SPLIT" \
  | tee "$WORK_ROOT/summary.txt"

echo "summary: $WORK_ROOT/summary.txt"
