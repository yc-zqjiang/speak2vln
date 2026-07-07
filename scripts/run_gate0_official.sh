#!/bin/bash
# Gate-0 GO/NO-GO on the OFFICIAL GSA-R2R fine-tuned GR-DUET checkpoint.
# Same probe as run_gate0.sh (frozen nav, argmax, no env adaptation) but resume_file
# points at the official released ckpt (one file, used for BOTH regions). Outputs to a
# SEPARATE per_ep dir so the self-trained Gate-0 results are untouched.
#   CKPT=/path/to/official.pt [SUBSAMPLE=0] [GPUS=0,1,2,3] bash scripts/run_gate0_official.sh
set -e
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CKPT=${CKPT:?set CKPT=path to official finetuned ckpt}
SUBSAMPLE=${SUBSAMPLE:-0}
GPUS=${GPUS:-0,1,2,3}
NGPU=$(echo $GPUS | tr ',' '\n' | grep -c .)
SRC=/home/kj/GSA_family/contribution2/gr_duet_src/map_nav_src
OUT=/home/kj/GSA_family/contribution2/experiments/gate0_official
PEDIR=$OUT/per_ep
mkdir -p $OUT/logs $PEDIR
cd $SRC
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
run_region () {
  local REGION=$1
  local SPLITS=""
  for u in $USERS; do SPLITS="$SPLITS,Validation_${REGION}_User_${u}"; done
  SPLITS=${SPLITS#,}
  echo "===== Gate-0(official) region=$REGION ckpt=$(basename $CKPT) subsample=$SUBSAMPLE ====="
  rm -f "$OUT/.torch_distributed_sync"
  CUDA_VISIBLE_DEVICES=$GPUS torchrun --standalone --nnodes=1 --nproc_per_node=$NGPU \
    r2r/main_nav.py $flag --resume_file "$CKPT" --gsa_val_splits "$SPLITS"
}
run_region Residential
run_region Non-residential
echo "=== Gate-0(official) done. per-ep flags in $PEDIR ==="
ls -la $PEDIR