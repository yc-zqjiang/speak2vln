#!/bin/bash
# Exp-3 navigator-FT honesty arm: warm-start from the OFFICIAL frozen GR-DUET and
# fine-tune on ONE user's styled paths 1-600 (--gsa_train_file). Then eval the FT
# checkpoint on the user's held-out 601-1200 (trained-user gain), another user
# (forgetting), and clean R2R (catastrophic forgetting) via run_gate1.sh.
# Single-GPU (small run). SMOKE: ITERS=100 LOGEVERY=50 SUBSAMPLE=10.
#   USER_=moira ITERS=4000 GPU=0 bash scripts/ft_navigator.sh
set -e
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
C2=/home/kj/GSA_family/contribution2
SRC=$C2/gr_duet_src/map_nav_src
USER_=${USER_:-moira}; REGION=${REGION:-Residential}
ITERS=${ITERS:-4000}; LOGEVERY=${LOGEVERY:-1000}; LR=${LR:-1e-5}; GPU=${GPU:-0}
SUBSAMPLE=${SUBSAMPLE:-30}
OFF=${OFF:-$C2/official_ckpt/gsa_r2r_grduet_finetuned.pt}
BERTCKPT=${BERTCKPT:-/home/kj/GSA-VLN/GR-DUET/pretrain_model_full_graph.pt}
TRAINF=$C2/experiments/baselines/ft_train/${REGION}_${USER_}_train600.json
OUTDIR=$C2/experiments/baselines/ft_nav/${REGION}_${USER_}
mkdir -p "$OUTDIR"

[ -f "$TRAINF" ] || REGION=$REGION USER_=$USER_ NTRAIN=600 \
  /home/kj/anaconda3/envs/gsavln/bin/python $C2/scripts/build_styled_train_split.py
cd "$SRC"
rm -f "$OUTDIR/.torch_distributed_sync"
echo "===== nav-FT: user=$USER_ iters=$ITERS lr=$LR warm-start=$(basename $OFF) ====="
CUDA_VISIBLE_DEVICES=$GPU /home/kj/anaconda3/envs/gsavln/bin/python r2r/main_nav.py \
  --root_dir ../datasets --dataset r2r --output_dir "$OUTDIR" \
  --world_size 1 --seed 627 --tokenizer bert \
  --enc_full_graph --graph_sprels --fusion dynamic \
  --expert_policy spl --train_alg dagger \
  --num_l_layers 9 --num_x_layers 4 --num_pano_layers 2 \
  --max_action_len 15 --max_instr_len 200 --batch_size 4 \
  --features clip.b16 --image_feat_size 512 --angle_feat_size 4 \
  --feat_dropout 0.4 --dropout 0.5 --gamma 0. --ml_weight 0.2 \
  --optim adamW --lr $LR --iters $ITERS --log_every $LOGEVERY \
  --max_traj_num 50 --fix_pano_embedding \
  --bert_ckpt_file "$BERTCKPT" \
  --resume_file "$OFF" \
  --gsa_train_file "$TRAINF" \
  --gsa_val_splits Validation_${REGION}_User_${USER_} \
  --gsa_subsample_per_scan $SUBSAMPLE
echo "===== nav-FT done; checkpoints in $OUTDIR/ckpts ====="
ls -la "$OUTDIR/ckpts" 2>/dev/null
