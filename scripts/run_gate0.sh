#!/bin/bash
# Gate-0 (contribution-3 user-style headroom probe):
# Run a FROZEN region-matched GR-DUET checkpoint on all 5 GSA-R2R Validation User
# splits (path-aligned across users), dumping per-episode success flags.
# The cross-user same-path SR spread (computed by analyze_gate0.py) is the kill-gate.
#
# Usage: [SUBSAMPLE=N] [GPUS=0,1,2,3] bash scripts/run_gate0.sh
#   SUBSAMPLE=0 (default) = all paths; N>0 = first N paths/scan (path-aligned).
set -e
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

SUBSAMPLE=${SUBSAMPLE:-0}
GPUS=${GPUS:-0,1,2,3}
NGPU=$(echo $GPUS | tr ',' '\n' | grep -c .)

SRC=/home/kj/GSA_family/contribution3/gr_duet_src/map_nav_src
OUT=/home/kj/GSA_family/contribution3/experiments/gate0
PEDIR=$OUT/per_ep
mkdir -p $OUT/logs $PEDIR
cd $SRC

CKPT_DIR=/home/kj/GSA-VLN/GR-DUET/datasets/R2R/exprs_map/finetune/dagger-clip.b16-seed.627-init.aug.45k/ckpts
USERS="child keith moira rachel sheldon"

flag="--root_dir ../datasets --dataset r2r --output_dir $OUT
  --seed 627 --tokenizer bert
  --enc_full_graph --graph_sprels --fusion dynamic
  --expert_policy spl --train_alg dagger
  --num_l_layers 9 --num_x_layers 4 --num_pano_layers 2
  --max_action_len 15 --max_instr_len 200 --batch_size 4
  --features clip.b16 --image_feat_size 512 --angle_feat_size 4
  --feat_dropout 0.4 --dropout 0.5 --gamma 0.
  --test --per_episode_dir $PEDIR --gsa_subsample_per_scan $SUBSAMPLE
  --world_size $NGPU"

run_region () {  # $1=region label in env name, $2=checkpoint basename
  local REGION=$1 CKPT=$CKPT_DIR/$2
  local SPLITS=""
  for u in $USERS; do SPLITS="$SPLITS,Validation_${REGION}_User_${u}"; done
  SPLITS=${SPLITS#,}
  echo "===== Gate-0 region=$REGION  ckpt=$2  subsample=$SUBSAMPLE ====="
  rm -f "$OUT/.torch_distributed_sync"
  CUDA_VISIBLE_DEVICES=$GPUS torchrun --standalone --nnodes=1 --nproc_per_node=$NGPU \
    r2r/main_nav.py $flag --resume_file "$CKPT" --gsa_val_splits "$SPLITS"
}

run_region Residential     best_Test_Residential_Basic_memory_train_50_True_memory
run_region Non-residential  best_Test_Non-residential_Basic_memory_train_50_True_memory

echo "=== Gate-0 done. per-episode flags in $PEDIR ==="
ls -la $PEDIR
