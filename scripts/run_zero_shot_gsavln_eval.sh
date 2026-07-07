#!/bin/bash
# Frozen GR-DUET eval for zero-shot GSA-VLN repairer arms.
#
# Required:
#   ARM=<arm tag>
#   SPLIT=Validation
#   REGION=Residential|Non-residential
#   USER_=moira
# Optional:
#   REWRITE=<id->text json>; omit for raw
#   OUT=/home/kj/GSA_family/contribution2/experiments/zero_shot_gsavln
#   GPUS=0
set -euo pipefail

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

C2=/home/kj/GSA_family/contribution2
SRC=$C2/gr_duet_src/map_nav_src
OUT=${OUT:-$C2/experiments/zero_shot_gsavln}
CKPT=${CKPT:-$C2/official_ckpt/gsa_r2r_grduet_finetuned.pt}
PY_BIN=${PY_BIN:-/home/kj/anaconda3/envs/gsavln/bin/python}
GPUS=${GPUS:-0}
NGPU=$(echo "$GPUS" | tr ',' '\n' | grep -c .)

ARM=${ARM:?set ARM}
SPLIT=${SPLIT:-Validation}
REGION=${REGION:-Residential}
USER=${USER_:-${USER:-moira}}
TAG=${SPLIT}_${REGION}_${USER}
PEDIR=$OUT/per_ep_${ARM}/$TAG
LOGDIR=$OUT/logs
mkdir -p "$PEDIR" "$LOGDIR"

cd "$SRC"
RW_ARGS=()
if [ "${REWRITE:-}" != "" ]; then
  RW_ARGS=(--gsa_rewrite_file "$REWRITE")
fi

if [ "$NGPU" -le 1 ]; then
  LAUNCH=("$PY_BIN")
else
  LAUNCH=(torchrun --standalone --nnodes=1 --nproc_per_node="$NGPU")
fi

CUDA_VISIBLE_DEVICES=$GPUS "${LAUNCH[@]}" \
  r2r/main_nav.py \
  --root_dir ../datasets --dataset r2r --output_dir "$OUT" \
  --seed 627 --tokenizer bert --world_size "$NGPU" \
  --enc_full_graph --graph_sprels --fusion dynamic \
  --expert_policy spl --train_alg dagger \
  --num_l_layers 9 --num_x_layers 4 --num_pano_layers 2 \
  --max_action_len 15 --max_instr_len 200 --batch_size 4 \
  --features clip.b16 --image_feat_size 512 --angle_feat_size 4 \
  --feat_dropout 0.4 --dropout 0.5 --gamma 0. \
  --resume_file "$CKPT" --test \
  --gsa_val_splits "${SPLIT}_${REGION}_User_${USER}" \
  --per_episode_dir "$PEDIR" \
  "${RW_ARGS[@]}"

echo "=== eval done: arm=$ARM split=$SPLIT region=$REGION user=$USER per_episode=$PEDIR ==="
