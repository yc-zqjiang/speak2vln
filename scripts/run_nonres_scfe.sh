#!/bin/bash
# Non-residential SCFE on OFFICIAL frozen GR-DUET, 4-GPU saturated.
# Uniform 600-ep jobs in waves of NGPU (gpu = i % NGPU): 20 eval jobs = 5 full waves,
# no idle GPU / no straggler. Phase A: infer rewrites (15). Phase B: eval raw+rewrite (20).
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
C2=/home/kj/GSA_family/contribution2; SCR=$C2/scripts
PY=/home/kj/anaconda3/envs/gsavln/bin/python
CKPT=$C2/official_ckpt/gsa_r2r_grduet_finetuned.pt
OUT=$C2/experiments/exp3_official; mkdir -p "$OUT/logs"
NGPU=4
USERS="moira sheldon keith child rachel"; SEEDS="627 628 629"

echo "===== PHASE A: infer Non-res rewrites (15 jobs, waves of $NGPU) ====="
i=0
for u in $USERS; do for s in $SEEDS; do
  gpu=$(( i % NGPU ))
  CUDA_VISIBLE_DEVICES=$gpu REGION=Non-residential HELDOUT=$u SEED=$s \
    $PY $SCR/exp3_infer_region.py > $OUT/logs/infer_${u}_nonres_s${s}.log 2>&1 &
  i=$(( i + 1 )); [ $(( i % NGPU )) -eq 0 ] && wait
done; done
wait
echo "infer done."

echo "===== PHASE B: eval raw + rewrite on official (20 jobs, waves of $NGPU) ====="
i=0
for u in $USERS; do
  # raw (seed-independent)
  REGION=Non-residential USER_=$u REWRITE=$OUT/${u}_Non-residential_all_s627_test_raw.json \
    TAG=${u}_nonres_raw OUT=$OUT CKPT=$CKPT GPUS=$(( i % NGPU )) \
    bash $SCR/run_gate1.sh > $OUT/logs/eval_${u}_nonres_raw.log 2>&1 &
  i=$(( i + 1 )); [ $(( i % NGPU )) -eq 0 ] && wait
  for s in $SEEDS; do
    REGION=Non-residential USER_=$u REWRITE=$OUT/${u}_Non-residential_all_s${s}_test_trained_rewrite.json \
      TAG=${u}_nonres_s${s}_rewrite OUT=$OUT CKPT=$CKPT GPUS=$(( i % NGPU )) \
      bash $SCR/run_gate1.sh > $OUT/logs/eval_${u}_nonres_s${s}.log 2>&1 &
    i=$(( i + 1 )); [ $(( i % NGPU )) -eq 0 ] && wait
  done
done
wait
echo "===== NONRES_SCFE_DONE ====="