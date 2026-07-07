#!/bin/bash
# Reproduce the IR2R (Iterative R2R) GR-DUET row from the Memoir paper, using the
# existing GR-DUET stack. Same training recipe as run_gsa_r2r.sh; only the data
# (plain R2R + prevalent aug, grouped into per-scene tours for eval) and the
# --ir2r switch differ. Memory model = GR-DUET's persistent graph, reset per tour
# at eval. Init from the same full_graph pretrain checkpoint.
#
# Targets (Memoir GR-DUET, per-episode metrics under iterative memory):
#   val_seen   SR ~61  SPL ~55
#   val_unseen SR ~73  SPL ~68
#
# bert-base-uncased pre-cached; stay offline. expandable_segments reduces frag.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

DATA_ROOT=../datasets
train_alg=dagger
features=clip.b16
ft_dim=512
ngpus=4
seed=627

name=ir2r-${train_alg}-${features}-seed.${seed}
outdir=../datasets/R2R/exprs_map/finetune/${name}

flag="--ir2r
    --root_dir ${DATA_ROOT}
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
    --val_every 1
    --ir2r_eval_splits val_unseen
    --optim adamW

    --features ${features}
    --image_feat_size ${ft_dim}
    --angle_feat_size 4

    --ml_weight 0.2

    --feat_dropout 0.4
    --dropout 0.5

    --gamma 0."

# ---- train (4-GPU DDP via torchrun) ----
rm -f "${outdir}/.torch_distributed_sync"
CUDA_VISIBLE_DEVICES='0,1,2,3' torchrun --standalone --nnodes=1 --nproc_per_node=${ngpus} \
    r2r/main_nav.py $flag \
    --bert_ckpt_file ../datasets/R2R/exprs_map/pretrain/cmt-vitbase-mlm.mrc.sap-init.lxmert-aug.speaker/ckpts/scratch_model_full_graph.pt \
    --aug ../datasets/R2R/annotations/pretrain_map/R2R_prevalent_aug_train_enc.jsonl \
    --max_traj_num 50 \
    --eval_first

# ---- final eval of the best checkpoint on val_seen + val_unseen ----
BEST="${outdir}/ckpts/best_ir2r"
if [ -f "$BEST" ]; then
    echo "Evaluating best checkpoint: $BEST"
    rm -f "${outdir}/.torch_distributed_sync"
    CUDA_VISIBLE_DEVICES='0,1,2,3' torchrun --standalone --nnodes=1 --nproc_per_node=${ngpus} \
        r2r/main_nav.py $flag \
        --resume_file "$BEST" \
        --test
else
    echo "No best_ir2r checkpoint found in ${outdir}/ckpts."
fi
