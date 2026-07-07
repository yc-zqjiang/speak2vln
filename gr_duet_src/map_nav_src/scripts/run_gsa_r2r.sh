# bert-base-uncased is pre-cached; stay offline (avoids failing HF network calls)
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
# reduce CUDA fragmentation on the 32GB cards
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

DATA_ROOT=../datasets

train_alg=dagger

features=clip.b16
ft_dim=512
obj_features=vitbase
obj_ft_dim=768

ngpus=4
seed=627

name=${train_alg}-${features}
name=${name}-seed.${seed}
name=${name}-init.aug.45k

outdir=../datasets/R2R/exprs_map/finetune/${name}

flag="--root_dir ${DATA_ROOT}
    --dataset r2r
    --output_dir ${outdir}
    --world_size ${ngpus}
    --seed ${seed}
    --tokenizer bert      

    --enc_full_graph
    --graph_sprels
    --fusion dynamic

    --expert_policy spl
    --train_alg ${train_alg}
    
    --num_l_layers 9
    --num_x_layers 4
    --num_pano_layers 2
    
    --max_action_len 15
    --max_instr_len 200

    --batch_size 4
    --lr 1e-5
    --iters 200000
    --log_every 1000
    --optim adamW

    --features ${features}
    --image_feat_size ${ft_dim}
    --angle_feat_size 4

    --ml_weight 0.2   

    --feat_dropout 0.4
    --dropout 0.5
    
    --gamma 0."

# train (4-GPU DDP via torchrun; reads LOCAL_RANK/RANK/WORLD_SIZE from env)
rm -f "${outdir}/.torch_distributed_sync"
CUDA_VISIBLE_DEVICES='0,1,2,3' torchrun --standalone --nnodes=1 --nproc_per_node=${ngpus} \
    r2r/main_nav.py $flag \
    --tokenizer bert \
    --bert_ckpt_file /home/kj/GSA-VLN/GR-DUET/pretrain_model_full_graph.pt \
    --aug ../datasets/R2R/annotations/ESA_Dataset/Train/prevalent_aug_train_enc.json \
    --max_traj_num 50 \
    --eval_first

# eval
# NOTE: use the same output dir that training above writes to (was hardcoded to
# seed.0 while training uses seed=${seed}, so it found no checkpoints).
MODEL_DIR="${outdir}/ckpts"
shopt -s nullglob
models=("$MODEL_DIR"/*)
if [ ${#models[@]} -eq 0 ]; then
    echo "No checkpoints found in $MODEL_DIR to evaluate (training must save some first)."
fi
for model in "${models[@]}"; do
    echo "Evaluating model: $model"
    rm -f "${outdir}/.torch_distributed_sync"
    CUDA_VISIBLE_DEVICES='0,1,2,3' torchrun --standalone --nnodes=1 --nproc_per_node=${ngpus} \
        r2r/main_nav.py $flag \
        --tokenizer bert \
        --resume_file "$model" \
        --test
done
