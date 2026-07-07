#!/bin/bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /home/kj/GSA-VLN/GR-DUET/map_nav_src
DATA_ROOT=../datasets; seed=627
outdir=../datasets/R2R/exprs_map/finetune/dagger-clip.b16-seed.627-init.aug.45k
flag="--root_dir ${DATA_ROOT} --dataset r2r --output_dir ${outdir} --world_size 4 --seed ${seed} --tokenizer bert --enc_full_graph --graph_sprels --fusion dynamic --expert_policy spl --train_alg dagger --num_l_layers 9 --num_x_layers 4 --num_pano_layers 2 --max_action_len 15 --max_instr_len 200 --batch_size 4 --lr 1e-5 --iters 200000 --log_every 1000 --optim adamW --features clip.b16 --image_feat_size 512 --angle_feat_size 4 --ml_weight 0.2 --feat_dropout 0.4 --dropout 0.5 --gamma 0."
for ck in best_Test_Residential_Basic_memory_train_50_True_memory best_Test_Non-residential_Basic_memory_train_50_True_memory best_Test_Non-residential_Scene_memory_train_50_True_memory; do
  echo "===EVAL ${ck}==="
  rm -f "${outdir}/.torch_distributed_sync"
  CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nnodes=1 --nproc_per_node=4 r2r/main_nav.py $flag --tokenizer bert --resume_file "${outdir}/ckpts/${ck}" --test
done
echo "===ALL_EVAL_DONE==="
