#!/bin/bash
# Three-arm SCFE validation on official VLN-CE / R2R-CE:
#   raw clean instructions, styled OOD instructions, and SCFE-rewritten styled instructions.
#
# Required:
#   VLNCE_ROOT=/path/to/VLN-CE
#   STYLED_MAP=/path/to/{episode_id:text}.json
#
# Run this from contribution3. The VLN-CE eval Python must be a Habitat/VLN-CE
# environment; SCFE generation can use the existing gsavln env.
set -euo pipefail

VLNCE_ROOT=${VLNCE_ROOT:?set VLNCE_ROOT=/path/to/VLN-CE}
STYLED_MAP=${STYLED_MAP:?set STYLED_MAP=/path/to/styled_text_map.json}

SPLIT=${SPLIT:-val_unseen}
GPU_IDS=${GPU_IDS:-"[0,1,2,3]"}
NUM_ENVIRONMENTS=${NUM_ENVIRONMENTS:-1}  # VLN-CE interprets this as envs per GPU.
EPISODE_COUNT=${EPISODE_COUNT:--1}
CONFIG=${CONFIG:-vlnce_baselines/config/r2r_baselines/cma_pm_da_aug_tune.yaml}
CKPT_DIR=${CKPT_DIR:-data/checkpoints/cma_pm_da_aug_tune}
VLNCE_PY=${VLNCE_PY:-/home/kj/anaconda3/envs/vlnce/bin/python}
SCFE_PY=${SCFE_PY:-/home/kj/anaconda3/envs/gsavln/bin/python}
MODEL_DIR=${MODEL_DIR:-/home/kj/GSA_family/contribution3/experiments/exp3/rewriter_moira_all_s627}
SRC_DATASET_ROOT=${SRC_DATASET_ROOT:-$VLNCE_ROOT/data/datasets/R2R_VLNCE_v1-3_preprocessed}
WORK_ROOT=${WORK_ROOT:-/home/kj/GSA_family/contribution3/experiments/vlnce_scfe}

mkdir -p "$WORK_ROOT"
RAW_DATASET="$WORK_ROOT/R2R_VLNCE_raw"
STYLED_DATASET="$WORK_ROOT/R2R_VLNCE_styled"
SCFE_DATASET="$WORK_ROOT/R2R_VLNCE_scfe"
CLEAN_MAP="$WORK_ROOT/${SPLIT}_clean_text.json"
SCFE_MAP="$WORK_ROOT/${SPLIT}_scfe_text.json"

echo "== Build raw dataset copy + clean text map =="
"$SCFE_PY" scripts/vlnce_prepare_dataset.py \
  --src-root "$SRC_DATASET_ROOT" \
  --dst-root "$RAW_DATASET" \
  --split "$SPLIT" \
  --dump-clean-text "$CLEAN_MAP"

echo "== Run SCFE rewriter over styled map =="
"$SCFE_PY" scripts/vlnce_scfe_infer.py \
  --input-text-map "$STYLED_MAP" \
  --output-text-map "$SCFE_MAP" \
  --model-dir "$MODEL_DIR"

echo "== Build styled and SCFE dataset variants =="
"$SCFE_PY" scripts/vlnce_prepare_dataset.py \
  --src-root "$SRC_DATASET_ROOT" \
  --dst-root "$STYLED_DATASET" \
  --split "$SPLIT" \
  --text-map "$STYLED_MAP" \
  --dump-applied-text "$WORK_ROOT/${SPLIT}_styled_applied_text.json"
"$SCFE_PY" scripts/vlnce_prepare_dataset.py \
  --src-root "$SRC_DATASET_ROOT" \
  --dst-root "$SCFE_DATASET" \
  --split "$SPLIT" \
  --text-map "$SCFE_MAP" \
  --dump-applied-text "$WORK_ROOT/${SPLIT}_scfe_applied_text.json"

run_arm() {
  local arm=$1
  local dataset_root=$2
  local results_dir="$WORK_ROOT/results_$arm"
  rm -rf "$results_dir"
  mkdir -p "$results_dir"
  echo "== VLN-CE eval: $arm =="
  "$SCFE_PY" scripts/vlnce_run_eval_arm.py \
    --vlnce-root "$VLNCE_ROOT" \
    --vlnce-python "$VLNCE_PY" \
    --config "$CONFIG" \
    --split "$SPLIT" \
    --episode-count "$EPISODE_COUNT" \
    --simulator-gpu-ids "$GPU_IDS" \
    --num-environments "$NUM_ENVIRONMENTS" \
    --ckpt-dir "$CKPT_DIR" \
    --results-dir "$results_dir" \
    --dataset-path "$dataset_root/{split}/{split}.json.gz" \
    --gt-path "$SRC_DATASET_ROOT/{split}/{split}_gt.json.gz" \
    --log-file "$results_dir/eval.log"
}

run_arm raw "$RAW_DATASET"
run_arm styled "$STYLED_DATASET"
run_arm scfe "$SCFE_DATASET"

"$SCFE_PY" scripts/vlnce_eval_summary.py \
  --raw "$WORK_ROOT/results_raw" \
  --styled "$WORK_ROOT/results_styled" \
  --scfe "$WORK_ROOT/results_scfe" \
  | tee "$WORK_ROOT/summary.txt"

echo "summary: $WORK_ROOT/summary.txt"
