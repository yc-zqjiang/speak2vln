#!/bin/bash
# Contribution-3 IR2R-User: eval the FROZEN ir2r navigator on one tour-file arm
# (standard | styled | scfe) under the iterative/tour persistent-memory setting.
# Single-GPU per arm (small tour splits mis-shard under DDP -> always world_size 1).
#   ARM=standard GPU=0 [MAXT=0] bash scripts/run_ir2r_eval_arm.sh
set -e
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ARM=${ARM:?set ARM=standard|styled|scfe}
GPU=${GPU:-0}
MAXT=${MAXT:-0}                 # cap tours for smoke test (0 = all 33)
PY=/home/kj/anaconda3/envs/gsavln/bin/python
SRC=/home/kj/GSA_family/contribution3/gr_duet_src/map_nav_src
IR2R_DIR=/home/kj/GSA_family/contribution3/experiments/ir2r_user
CKPT=/home/kj/GSA-VLN/GR-DUET/datasets/R2R/exprs_map/finetune/ir2r-dagger-clip.b16-seed.627/ckpts/best_ir2r
OUT=$IR2R_DIR/eval/$ARM
mkdir -p "$OUT"
cd "$SRC"
echo "===== IR2R-User eval | ARM=$ARM GPU=$GPU MAXT=$MAXT ====="
CUDA_VISIBLE_DEVICES=$GPU $PY r2r/main_nav.py \
  --ir2r \
  --root_dir ../datasets \
  --dataset r2r \
  --output_dir "$OUT" \
  --world_size 1 \
  --seed 627 \
  --tokenizer bert \
  --enc_full_graph --graph_sprels --fusion dynamic \
  --expert_policy spl --train_alg dagger \
  --num_l_layers 9 --num_x_layers 4 --num_pano_layers 2 \
  --max_action_len 15 --max_instr_len 200 \
  --batch_size 4 \
  --features clip.b16 --image_feat_size 512 --angle_feat_size 4 \
  --feat_dropout 0.4 --dropout 0.5 --gamma 0. \
  --ir2r_dir_override "$IR2R_DIR" \
  --ir2r_custom_splits "$ARM" \
  --ir2r_max_tours "$MAXT" \
  --resume_file "$CKPT" \
  --test
echo "===== done ARM=$ARM ; results: $OUT/ir2r_results_best_ir2r.json ====="
