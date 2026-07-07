#!/bin/bash
# Batch runner for the GSA-VLN / GR-DUET universal converger experiment.
#
# STAGE=smoke|louo|fewshot|unpaired|summary|all
# USER_LIST="moira sheldon" KS="1 5 10" SEEDS="627 628 629" bash scripts/run_universal_converger_gsa_vln.sh
set -euo pipefail

C2=/home/kj/GSA_family/contribution2
PY_BIN=${PY_BIN:-/home/kj/anaconda3/envs/gsavln/bin/python}
STAGE=${STAGE:-all}
USER_LIST=${USER_LIST:-"child keith moira rachel sheldon"}
SEEDS=${SEEDS:-"627 628 629"}
KS=${KS:-"1 5 10 20 50"}
TRAIN_GPU=${TRAIN_GPU:-0}
EVAL_GPU=${EVAL_GPU:-0}
RUN_FROM_SCRATCH=${RUN_FROM_SCRATCH:-1}
UC=$C2/experiments/universal_converger/gsa_vln
mkdir -p "$UC/logs" "$UC/reports"

run_eval_compare() {
  local user=$1
  local tag=$2
  local label=$3
  if [ "${FORCE_EVAL:-0}" = "1" ] || [ ! -f "$UC/per_ep_canon_${tag}/Validation_Residential_User_${user}.json" ]; then
    USER_=$user TAG=$tag GPUS=$EVAL_GPU bash "$C2/scripts/run_uc_eval.sh" \
      2>&1 | tee "$UC/logs/eval_${tag}.log"
  else
    echo "eval exists, skipping: $UC/per_ep_canon_${tag}/Validation_Residential_User_${user}.json"
  fi
  NOREW="$C2/experiments/duet_style/per_ep_canon_${user}_raw" \
  ARMPE="$UC/per_ep_canon_${tag}" \
  RAWTEXT="$UC/raw/${user}_heldout_raw.json" \
  ARMTEXT="$UC/rewrites/${tag}.json" \
  LABEL="$label" \
  "$PY_BIN" "$C2/scripts/compare_arm_generic.py" \
    2>&1 | tee "$UC/reports/compare_${tag}.txt"
}

run_louo_user() {
  local user=$1
  local tag="${user}_louo_universal"
  CUDA_VISIBLE_DEVICES=$TRAIN_GPU "$PY_BIN" "$C2/scripts/uc_train.py" \
    --target "$user" --mode louo \
    2>&1 | tee "$UC/logs/train_${tag}.log"
  CUDA_VISIBLE_DEVICES=$TRAIN_GPU "$PY_BIN" "$C2/scripts/uc_infer.py" \
    --target "$user" --tag "$tag" \
    2>&1 | tee "$UC/logs/infer_${tag}.log"
  run_eval_compare "$user" "$tag" "$user universal converger"
}

run_fewshot_user() {
  local user=$1
  local k=$2
  local seed=$3
  local tag="${user}_fewshot_k${k}_s${seed}"
  CUDA_VISIBLE_DEVICES=$TRAIN_GPU "$PY_BIN" "$C2/scripts/uc_train.py" \
    --target "$user" --mode fewshot --k "$k" --seed "$seed" \
    2>&1 | tee "$UC/logs/train_${tag}.log"
  CUDA_VISIBLE_DEVICES=$TRAIN_GPU "$PY_BIN" "$C2/scripts/uc_infer.py" \
    --target "$user" --tag "$tag" \
    2>&1 | tee "$UC/logs/infer_${tag}.log"
  run_eval_compare "$user" "$tag" "$user fewshot k=$k seed=$seed"

  if [ "$RUN_FROM_SCRATCH" = "1" ]; then
    local scratch="${user}_from_scratch_k${k}_s${seed}"
    CUDA_VISIBLE_DEVICES=$TRAIN_GPU "$PY_BIN" "$C2/scripts/uc_train.py" \
      --target "$user" --mode from_scratch --k "$k" --seed "$seed" \
      2>&1 | tee "$UC/logs/train_${scratch}.log"
    CUDA_VISIBLE_DEVICES=$TRAIN_GPU "$PY_BIN" "$C2/scripts/uc_infer.py" \
      --target "$user" --tag "$scratch" \
      2>&1 | tee "$UC/logs/infer_${scratch}.log"
    run_eval_compare "$user" "$scratch" "$user from-scratch k=$k seed=$seed"
  fi
}

run_unpaired_user() {
  local user=$1
  local tag="${user}_unpaired_rerank"
  CUDA_VISIBLE_DEVICES=$TRAIN_GPU "$PY_BIN" "$C2/scripts/uc_unpaired_rerank.py" \
    --target "$user" --tag "$tag" \
    2>&1 | tee "$UC/logs/infer_${tag}.log"
  run_eval_compare "$user" "$tag" "$user unpaired rerank"
}

if [ "$STAGE" = "smoke" ]; then
  USER_LIST=${USER_LIST:-"moira"}
  first_user=$(echo "$USER_LIST" | awk '{print $1}')
  run_louo_user "$first_user"
  "$PY_BIN" "$C2/scripts/uc_compare_summary.py"
  exit 0
fi

if [ "$STAGE" = "louo" ] || [ "$STAGE" = "all" ]; then
  for user in $USER_LIST; do
    run_louo_user "$user"
  done
fi

if [ "$STAGE" = "fewshot" ] || [ "$STAGE" = "all" ]; then
  for user in $USER_LIST; do
    if [ ! -d "$UC/models/${user}_louo_universal" ]; then
      run_louo_user "$user"
    fi
    for k in $KS; do
      for seed in $SEEDS; do
        run_fewshot_user "$user" "$k" "$seed"
      done
    done
  done
fi

if [ "$STAGE" = "unpaired" ] || [ "$STAGE" = "all" ]; then
  for user in $USER_LIST; do
    if [ ! -d "$UC/models/${user}_louo_universal" ]; then
      run_louo_user "$user"
    fi
    run_unpaired_user "$user"
  done
fi

"$PY_BIN" "$C2/scripts/uc_compare_summary.py"
