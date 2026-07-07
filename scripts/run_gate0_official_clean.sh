#!/bin/bash
# CLEAN Gate-0 on official ckpt: one SINGLE-GPU process per user (avoids the 4-GPU
# env.py:107 all_gather truncation that capped the full 9000-instr split to ~3000).
# Residential, full split, 5 users distributed across 4 GPUs. Raw (no rewrite file).
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CKPT=/home/kj/GSA_family/contribution2/official_ckpt/gsa_r2r_grduet_finetuned.pt
SRC=/home/kj/GSA_family/contribution2/gr_duet_src/map_nav_src
OUT=/home/kj/GSA_family/contribution2/experiments/gate0_official_clean
PEDIR=$OUT/per_ep
mkdir -p "$OUT/logs" "$PEDIR"; cd "$SRC"
PY=/home/kj/anaconda3/envs/gsavln/bin/python
REGION=${REGION:-Residential}
i=0
for u in child keith moira rachel sheldon; do
  gpu=$(( i % 4 ))
  CUDA_VISIBLE_DEVICES=$gpu $PY r2r/main_nav.py \
    --root_dir ../datasets --dataset r2r --output_dir "$OUT" \
    --seed 627 --tokenizer bert --world_size 1 \
    --enc_full_graph --graph_sprels --fusion dynamic \
    --expert_policy spl --train_alg dagger \
    --num_l_layers 9 --num_x_layers 4 --num_pano_layers 2 \
    --max_action_len 15 --max_instr_len 200 --batch_size 4 \
    --features clip.b16 --image_feat_size 512 --angle_feat_size 4 \
    --feat_dropout 0.4 --dropout 0.5 --gamma 0. \
    --test --per_episode_dir "$PEDIR" --gsa_subsample_per_scan 0 \
    --resume_file "$CKPT" --gsa_val_splits Validation_${REGION}_User_${u} \
    > "$OUT/logs/${u}.log" 2>&1 &
  i=$(( i + 1 ))
  [ $(( i % 4 )) -eq 0 ] && wait
done
wait
echo "===== CLEAN Gate-0 done (single-GPU per user, full split) ====="
for u in child keith moira rachel sheldon; do
  f="$PEDIR/Validation_${REGION}_User_${u}.json"
  [ -f "$f" ] && $PY -c "import json;d=json.load(open('$f'));print('  $u n=',len(d['success']),'SR=%.2f'%(100*sum(d['success'].values())/len(d['success'])))"
done