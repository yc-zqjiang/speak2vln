#!/bin/bash
# Evaluate one classic R2R official split arm with frozen GR-DUET.
#
# Required:
#   ARM=<name>
# Optional:
#   REWRITE=<json {instr_id:text}>  # if omitted, raw official instructions
#   SPLIT=val_unseen
#   MAXE=0                         # 0 = all episodes, else prefix cap
#   NO_MEMORY=1                    # classic R2R independent-episode semantics
set -e

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

C2=/home/kj/GSA_family/contribution2
PY=${PY:-/home/kj/anaconda3/envs/gsavln/bin/python}
SRC=$C2/gr_duet_src/map_nav_src
ARM=${ARM:?set ARM}
GPU=${GPU:-0}
SPLIT=${SPLIT:-val_unseen}
MAXE=${MAXE:-0}
OUT_ROOT=${OUT_ROOT:-$C2/experiments/navie_r2r/eval}
CKPT=${CKPT:-$C2/gr_duet_src/datasets/R2R/exprs_map/finetune/dagger-clip.b16-seed.627-init.aug.45k/ckpts/best_Test_Residential_Basic_memory_train_50_True_memory}
OUT=$OUT_ROOT/$ARM
mkdir -p "$OUT/per_ep"

rewrite_args=()
if [[ -n "${REWRITE:-}" ]]; then
  rewrite_args=(--gsa_rewrite_file "$REWRITE")
fi

mem_args=()
if [[ "${NO_MEMORY:-1}" == "1" ]]; then
  mem_args=(--no_memory)
fi

cd "$SRC"
echo "===== R2R official eval | ARM=$ARM SPLIT=$SPLIT GPU=$GPU MAXE=$MAXE ====="
CUDA_VISIBLE_DEVICES=$GPU CERTIN_ENTROPY_DUMP=1 $PY r2r/main_nav.py \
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
  --r2r_official_splits "$SPLIT" \
  --r2r_max_episodes "$MAXE" \
  --resume_file "$CKPT" \
  --per_episode_dir "$OUT/per_ep" \
  "${rewrite_args[@]}" \
  "${mem_args[@]}" \
  --test
echo "===== done ARM=$ARM ; per_ep: $OUT/per_ep/${SPLIT}.json ====="
