#!/bin/bash
# Parallel per-user few-shot runner. Each user runs its own sequential
# few-shot/from-scratch sweep on one GPU, while users are batched over GPUs.
set -euo pipefail

C2=/home/kj/GSA_family/contribution2
UC=$C2/experiments/universal_converger/gsa_vln
PY_BIN=${PY_BIN:-/home/kj/anaconda3/envs/gsavln/bin/python}
USER_LIST=${USER_LIST:-"child keith moira rachel sheldon"}
GPU_LIST=${GPU_LIST:-"0 1 2 3"}
KS=${KS:-"1 5 10 20 50"}
SEEDS=${SEEDS:-"627 628 629"}
RUN_FROM_SCRATCH=${RUN_FROM_SCRATCH:-1}
mkdir -p "$UC/logs"

read -r -a gpus <<< "$GPU_LIST"
if [ "${#gpus[@]}" -eq 0 ]; then
  echo "GPU_LIST is empty" >&2
  exit 2
fi

pids=()
names=()

wait_group() {
  local failed=0
  local i=0
  for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
      echo "fewshot job failed: ${names[$i]}" >&2
      failed=1
    fi
    i=$((i + 1))
  done
  pids=()
  names=()
  if [ "$failed" -ne 0 ]; then
    exit 1
  fi
}

idx=0
for user in $USER_LIST; do
  gpu=${gpus[$((idx % ${#gpus[@]}))]}
  log="$UC/logs/fewshot_${user}.batch.log"
  echo "launch user=$user gpu=$gpu log=$log"
  (
    STAGE=fewshot \
    USER_LIST="$user" \
    KS="$KS" \
    SEEDS="$SEEDS" \
    RUN_FROM_SCRATCH="$RUN_FROM_SCRATCH" \
    TRAIN_GPU="$gpu" \
    EVAL_GPU="$gpu" \
    PY_BIN="$PY_BIN" \
    bash "$C2/scripts/run_universal_converger_gsa_vln.sh"
  ) > "$log" 2>&1 &
  pids+=("$!")
  names+=("$user")
  idx=$((idx + 1))
  if [ "$((idx % ${#gpus[@]}))" -eq 0 ]; then
    wait_group
  fi
done

if [ "${#pids[@]}" -gt 0 ]; then
  wait_group
fi

"$PY_BIN" "$C2/scripts/uc_compare_summary.py"

