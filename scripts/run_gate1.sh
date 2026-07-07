#!/bin/bash
# Gate-1 (parameterized): eval FROZEN navigator on a user's paths with instructions
# REWRITTEN to canonical R2R style. Single-GPU (small splits mis-shard under DDP).
#   REGION=Residential|Non-residential USER=moira REWRITE=<json> [GPUS=0] bash scripts/run_gate1.sh
set -e
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
GPUS=${GPUS:-0}; NGPU=$(echo $GPUS | tr ',' '\n' | grep -c .)
REGION=${REGION:-Residential}; USER=${USER_:-${USER:-moira}}
SRC=/home/kj/GSA_family/contribution3/gr_duet_src/map_nav_src
OUT=${OUT:-/home/kj/GSA_family/contribution3/experiments/gate1}
REWRITE=${REWRITE:?set REWRITE=path to canonical json}
TAG=${TAG:-${REGION}_${USER}}
PEDIR=$OUT/per_ep_canon_${TAG}
mkdir -p $OUT/logs $PEDIR; cd $SRC
CKPT=${CKPT:-/home/kj/GSA-VLN/GR-DUET/datasets/R2R/exprs_map/finetune/dagger-clip.b16-seed.627-init.aug.45k/ckpts/best_Test_${REGION}_Basic_memory_train_50_True_memory}

rm -f "$OUT/.torch_distributed_sync_${TAG}"
PY_BIN=${PY_BIN:-/home/kj/anaconda3/envs/gsavln/bin/python}
# single-GPU -> plain python (no torchrun rendezvous; safe for parallel sweeps);
# multi-GPU -> torchrun.
if [ "$NGPU" -le 1 ]; then
  LAUNCH="$PY_BIN"
else
  LAUNCH="torchrun --standalone --nnodes=1 --nproc_per_node=$NGPU"
fi
CUDA_VISIBLE_DEVICES=$GPUS $LAUNCH \
  r2r/main_nav.py \
  --root_dir ../datasets --dataset r2r --output_dir $OUT \
  --seed 627 --tokenizer bert --world_size $NGPU \
  --enc_full_graph --graph_sprels --fusion dynamic \
  --expert_policy spl --train_alg dagger \
  --num_l_layers 9 --num_x_layers 4 --num_pano_layers 2 \
  --max_action_len 15 --max_instr_len 200 --batch_size 4 \
  --features clip.b16 --image_feat_size 512 --angle_feat_size 4 \
  --feat_dropout 0.4 --dropout 0.5 --gamma 0. \
  --resume_file "$CKPT" --test ${NO_MEMORY:+--no_memory} \
  --gsa_val_splits Validation_${REGION}_User_${USER} \
  --gsa_rewrite_file "$REWRITE" --per_episode_dir $PEDIR
echo "=== Gate-1 eval done: ${TAG}; per-episode in $PEDIR ==="
