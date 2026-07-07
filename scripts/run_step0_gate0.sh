#!/bin/bash
# Step-0 shared Gate-0: untrained input-only FLOOR controls (paraphrase + zero-shot
# generic flan-T5-base) on the load-bearing style-OOD users, through the OFFICIAL
# frozen GR-DUET, paired-McNemar vs the existing no-rewrite. If a trivial untrained
# transform matches SCFE -> the per-user-training claim is a wrapper artifact -> halt.
set -e
cd /home/kj/GSA_family/contribution2
GP=/home/kj/anaconda3/envs/gsavln/bin/python
OFF=$PWD/official_ckpt/gsa_r2r_grduet_finetuned.pt
USERS="${USERS:-moira sheldon}"
ARMS="${ARMS:-paraphrase generic_zs}"
mkdir -p experiments/baselines/logs

echo "===== [1/3] generate untrained rewrite jsons (flan-t5-base) ====="
for U in $USERS; do for A in $ARMS; do
  REGION=Residential USER_=$U ARM=$A CUDA_VISIBLE_DEVICES=0 $GP scripts/generic_normalize_infer.py \
    > experiments/baselines/logs/gen_${U}_${A}.log 2>&1
  echo "  gen $U/$A -> $(tail -1 experiments/baselines/logs/gen_${U}_${A}.log)"
done; done

echo "===== [2/3] eval each arm through OFFICIAL frozen GR-DUET (round-robin 4 GPUs) ====="
g=0
for U in $USERS; do for A in $ARMS; do
  REGION=Residential USER_=$U REWRITE=$PWD/experiments/baselines/Residential_${U}_${A}.json \
    CKPT=$OFF TAG=Res_${U}_${A} GPUS=$g bash scripts/run_gate1.sh \
    > experiments/baselines/logs/eval_${U}_${A}.log 2>&1 &
  echo "  launched eval $U/$A on GPU$g"
  g=$(( (g+1) % 4 ))
done; done
wait
echo "  all evals done"

echo "===== [3/3] paired McNemar vs no-rewrite (SCFE official baseline) ====="
for U in $USERS; do for A in $ARMS; do
  NOREW=experiments/exp3_official/per_ep_canon_${U}_all_raw \
    ARMPE=experiments/gate1/per_ep_canon_Res_${U}_${A} \
    RAWTEXT=experiments/exp3_official/${U}_Residential_all_s627_test_raw.json \
    ARMTEXT=experiments/baselines/Residential_${U}_${A}.json \
    LABEL="GATE0 ${U}/${A}" $GP scripts/compare_arm_generic.py || true
  echo ""
done; done
echo "===== Gate-0 done. PASS-to-continue: paraphrase <= +1.0 AND generic_zs <= SCFE-1.5 on both users ====="
