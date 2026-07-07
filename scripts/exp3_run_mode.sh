#!/bin/bash
# One (HELDOUT, MODE, SEED) run on a single GPU: train -> infer -> eval -> compare.
# GPU pinned by caller via GPUS env (run_gate1.sh + CUDA_VISIBLE_DEVICES below).
set -e
export HELDOUT=${HELDOUT:-moira} MODE=${MODE:-all} SEED=${SEED:-627}
SUF=${MODE}_s${SEED}
GPUS=${GPUS:-0}
PY=/home/kj/anaconda3/envs/gsavln/bin/python
cd /home/kj/GSA_family/contribution2
echo "===== [$HELDOUT $MODE seed=$SEED gpu=$GPUS] TRAIN ====="
CUDA_VISIBLE_DEVICES=$GPUS $PY scripts/exp3_train.py
echo "===== [$HELDOUT $MODE seed=$SEED] INFER ====="
CUDA_VISIBLE_DEVICES=$GPUS $PY scripts/exp3_infer.py
echo "===== [$HELDOUT $MODE seed=$SEED] EVAL ====="
REGION=Residential USER_=$HELDOUT TAG=exp3_${HELDOUT}_${SUF} GPUS=$GPUS \
  REWRITE=/home/kj/GSA_family/contribution2/experiments/exp3/${HELDOUT}_${SUF}_test_trained_rewrite.json \
  bash scripts/run_gate1.sh
echo "===== [$HELDOUT $MODE seed=$SEED] COMPARE ====="
$PY scripts/exp3_compare.py
echo "===== [$HELDOUT $MODE seed=$SEED] DONE ====="
