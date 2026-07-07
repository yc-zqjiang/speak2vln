#!/bin/bash
set -e
export HELDOUT=moira
PY=/home/kj/anaconda3/envs/gsavln/bin/python
cd /home/kj/GSA_family/contribution2
echo "===== [1/4] TRAIN flan-T5 (LOUO, held-out=moira) ====="
CUDA_VISIBLE_DEVICES=0 $PY scripts/exp3_train.py
echo "===== [2/4] INFER on moira fresh paths 600:1200 ====="
CUDA_VISIBLE_DEVICES=0 $PY scripts/exp3_infer.py
echo "===== [3/4] EVAL navigator on trained-rewritten instructions ====="
REGION=Residential USER_=moira TAG=exp3_moira_trained GPUS=0 \
  REWRITE=/home/kj/GSA_family/contribution2/experiments/exp3/moira_test_trained_rewrite.json \
  bash scripts/run_gate1.sh
echo "===== [4/4] COMPARE ====="
$PY scripts/exp3_compare.py
echo "===== EXP3 DONE ====="
