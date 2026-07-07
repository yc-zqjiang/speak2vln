#!/bin/bash
# Step-2 Exp-2: on-robot small-LLM rewriter arms (SR-regime competitors to SCFE),
# all through the OFFICIAL frozen GR-DUET on the SAME held-out ids, paired-McNemar.
#   flan-t5-base UNTRAINED few-shot (param-matched to SCFE) + Qwen2.5-VL zero/few-shot.
# Gate-0 already produced paraphrase + generic_zs (= flan-t5 zero-shot).
set -e
cd /home/kj/GSA_family/contribution3
GP=/home/kj/anaconda3/envs/gsavln/bin/python
ACE=/home/kj/anaconda3/envs/ace0_5090/bin/python
SNAP=/home/kj/datasets/qwen_weights/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/cc594898137f460bfe9f0759e9844b3ce807cfb5
OFF=$PWD/official_ckpt/gsa_r2r_grduet_finetuned.pt
USERS="${USERS:-moira sheldon}"
mkdir -p experiments/baselines/logs

echo "===== [1] generate small-LLM rewrite arms ====="
for U in $USERS; do
  REGION=Residential USER_=$U MODE=fewshot BACKEND=t5 CUDA_VISIBLE_DEVICES=0 \
    $GP scripts/exp2_smallllm_infer.py > experiments/baselines/logs/gen_t5fs_${U}.log 2>&1 \
    && echo "  t5 fewshot $U OK" || { echo "  t5 fewshot $U FAIL"; tail -3 experiments/baselines/logs/gen_t5fs_${U}.log; }
done
for U in $USERS; do for M in zeroshot fewshot; do
  REGION=Residential USER_=$U MODE=$M BACKEND=qwenvl STYLEB_QWENVL=$SNAP CUDA_VISIBLE_DEVICES=0 \
    $ACE scripts/exp2_smallllm_infer.py > experiments/baselines/logs/gen_qwen_${M}_${U}.log 2>&1 \
    && echo "  qwen $M $U OK" || { echo "  qwen $M $U FAIL"; tail -3 experiments/baselines/logs/gen_qwen_${M}_${U}.log; }
done; done

echo "===== [2] eval all arms (round-robin 4 GPUs) ====="
JOBS=()
for U in $USERS; do
  JOBS+=("$U|smallllm_flan-t5-base_Residential_${U}_fewshot|t5fs")
  JOBS+=("$U|smallllm_qwen2.5-vl-7b_Residential_${U}_zeroshot|qwenzs")
  JOBS+=("$U|smallllm_qwen2.5-vl-7b_Residential_${U}_fewshot|qwenfs")
done
g=0
for J in "${JOBS[@]}"; do
  IFS='|' read -r U FILE TAG <<< "$J"
  [ -f experiments/exp2/${FILE}.json ] || { echo "  MISSING ${FILE}.json, skip"; continue; }
  REGION=Residential USER_=$U REWRITE=$PWD/experiments/exp2/${FILE}.json \
    CKPT=$OFF TAG=Res_${U}_${TAG} GPUS=$g bash scripts/run_gate1.sh \
    > experiments/baselines/logs/eval_${U}_${TAG}.log 2>&1 &
  echo "  launched eval $U/$TAG on GPU$g"
  g=$(( (g+1) % 4 ))
done
wait
echo "  all evals done"

echo "===== [3] compare vs no-rewrite (SCFE ref: moira +7.83, sheldon +5.28) ====="
for U in $USERS; do for TAG in t5fs qwenzs qwenfs; do
  [ -d experiments/gate1/per_ep_canon_Res_${U}_${TAG} ] || continue
  NOREW=experiments/exp3_official/per_ep_canon_${U}_all_raw \
    ARMPE=experiments/gate1/per_ep_canon_Res_${U}_${TAG} \
    LABEL="EXP2 ${U}/${TAG}" $GP scripts/compare_arm_generic.py 2>&1 | grep -E "###|DELTA|McNemar|GATE \(" || true
  echo ""
done; done
echo "===== Exp-2 done. SCFE should BEAT these (per-user training matters) ====="
