#!/bin/bash
# Evaluate NavIE-v2 dataset variants on official VLN-CE / R2R-CE.
set -euo pipefail

ROOT_DIR=${ROOT_DIR:-/home/kj/GSA_family/contribution3}
VLNCE_ROOT=${VLNCE_ROOT:-$ROOT_DIR/third_party/VLN-CE}
SCFE_PY=${SCFE_PY:-/home/kj/anaconda3/envs/gsavln/bin/python}
VLNCE_PY=${VLNCE_PY:-/home/kj/anaconda3/envs/vlnce/bin/python}

SPLIT=${SPLIT:-val_unseen}
SRC_DATASET_ROOT=${SRC_DATASET_ROOT:-$VLNCE_ROOT/data/datasets/R2R_VLNCE_v1-3_preprocessed}
WORK_ROOT=${WORK_ROOT:-$ROOT_DIR/experiments/navie_vlnce}
PREFIX=${PREFIX:-navie_vla}
PROFILE=${PROFILE:-vla}
NUM_ENHANCED=${NUM_ENHANCED:-4}
EPISODE_LIMIT=${EPISODE_LIMIT:-0}
PREPARE=${PREPARE:-1}
OVERWRITE=${OVERWRITE:-0}

GPU_IDS=${GPU_IDS:-"[0,1,2,3]"}
NUM_ENVIRONMENTS=${NUM_ENVIRONMENTS:-1}
EPISODE_COUNT=${EPISODE_COUNT:--1}
CONFIG=${CONFIG:-vlnce_baselines/config/r2r_baselines/cma_pm_da_aug_tune.yaml}
CKPT_DIR=${CKPT_DIR:-data/checkpoints/cma_pm_da_aug_tune}

if [ "$PREPARE" = "1" ]; then
  ROOT_DIR="$ROOT_DIR" VLNCE_ROOT="$VLNCE_ROOT" PY_BIN="$SCFE_PY" \
    SPLIT="$SPLIT" SRC_DATASET_ROOT="$SRC_DATASET_ROOT" WORK_ROOT="$WORK_ROOT" \
    PREFIX="$PREFIX" PROFILE="$PROFILE" NUM_ENHANCED="$NUM_ENHANCED" EPISODE_LIMIT="$EPISODE_LIMIT" \
    bash "$ROOT_DIR/scripts/run_navie_vlnce_prepare.sh"
fi

ARM_INDEX="$WORK_ROOT/${PREFIX}_arms.tsv"
if [ ! -f "$ARM_INDEX" ]; then
  echo "missing arm index: $ARM_INDEX" >&2
  echo "run scripts/run_navie_vlnce_prepare.sh first, or set PREPARE=1" >&2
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

run_arm() {
  local arm=$1
  local dataset_root="$WORK_ROOT/R2R_VLNCE_${arm}"
  local results_dir="$WORK_ROOT/results_${arm}"
  local result_file="$results_dir/stats_ckpt_0_${SPLIT}.json"
  if [ ! -f "$dataset_root/$SPLIT/${SPLIT}.json.gz" ]; then
    echo "missing dataset for arm=$arm: $dataset_root" >&2
    exit 2
  fi
  if [ "$OVERWRITE" != "1" ] && [ -f "$result_file" ]; then
    echo "== skip VLN-CE arm=$arm, existing $result_file =="
    return
  fi
  if [ "$OVERWRITE" = "1" ]; then
    rm -rf "$results_dir"
  fi
  mkdir -p "$results_dir"
  echo "== VLN-CE eval arm=$arm =="
  "$SCFE_PY" "$ROOT_DIR/scripts/vlnce_run_eval_arm.py" \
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

for arm in "${ARM_LIST[@]}"; do
  run_arm "$arm"
done

SUMMARY_ARGS=(
  "$ROOT_DIR/scripts/navie_vln_family_summary.py"
  --raw "$WORK_ROOT/results_${RAW_ARM}"
  --raw-name "$RAW_ARM"
  --split "$SPLIT"
  --mode official
  --metrics success spl ndtw distance_to_goal oracle_success
)
for arm in "${ARM_LIST[@]}"; do
  if [ "$arm" != "$RAW_ARM" ]; then
    SUMMARY_ARGS+=(--arm "$arm=$WORK_ROOT/results_${arm}")
  fi
done

"$SCFE_PY" "${SUMMARY_ARGS[@]}" | tee "$WORK_ROOT/${PREFIX}_vlnce_summary.txt"
echo "summary: $WORK_ROOT/${PREFIX}_vlnce_summary.txt"
