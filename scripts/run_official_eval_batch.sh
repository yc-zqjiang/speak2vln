#!/bin/bash
# Batch eval on the OFFICIAL GSA-R2R frozen GR-DUET: Gate-1 oracle cells + Exp-3 main
# (trained-rewrite + raw) for all 5 users x 3 seeds. Reuses existing rewrite jsons
# (rewriter is navigator-agnostic). 4-GPU round-robin, single-GPU per job (no DDP miscount).
set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CKPT_OFFICIAL=/home/kj/GSA_family/contribution2/official_ckpt/gsa_r2r_grduet_finetuned.pt
SCR=/home/kj/GSA_family/contribution2/scripts
G1=/home/kj/GSA_family/contribution2/experiments/gate1
E3=/home/kj/GSA_family/contribution2/experiments/exp3
GATE1_OUT=/home/kj/GSA_family/contribution2/experiments/gate1_official
EXP3_OUT=/home/kj/GSA_family/contribution2/experiments/exp3_official
mkdir -p "$GATE1_OUT/logs" "$EXP3_OUT/logs"
NGPU=4

# job spec: "REGION|USER|REWRITE_FILE|TAG|OUT_DIR"
jobs=()
# --- Gate-1 oracle (LLM-canonical, paths 1-600) ---
for cell in Residential_moira Residential_sheldon Residential_keith Residential_child Residential_rachel Non-residential_moira; do
  region=${cell%_*}; user=${cell##*_}
  jobs+=("$region|$user|$G1/${cell}_canon_600.json|${cell}|$GATE1_OUT")
done
# --- Exp-3 main: trained-rewrite, 5 users x 3 seeds (paths 601-1200, Residential) ---
for user in moira sheldon keith child rachel; do
  for seed in 627 628 629; do
    jobs+=("Residential|$user|$E3/${user}_all_s${seed}_test_trained_rewrite.json|${user}_all_s${seed}_rewrite|$EXP3_OUT")
  done
done
# --- Exp-3 main: RAW (seed-independent; one per user, via same mechanism) ---
for user in moira sheldon keith child rachel; do
  jobs+=("Residential|$user|$E3/${user}_all_s627_test_raw.json|${user}_all_raw|$EXP3_OUT")
done

echo "total jobs: ${#jobs[@]}"
i=0
for job in "${jobs[@]}"; do
  IFS='|' read -r region user rewrite tag out <<< "$job"
  if [ ! -f "$rewrite" ]; then echo "SKIP (missing) $tag : $rewrite"; continue; fi
  gpu=$(( i % NGPU ))
  echo "[gpu$gpu] launch $tag"
  REGION="$region" USER_="$user" REWRITE="$rewrite" TAG="$tag" OUT="$out" \
    CKPT="$CKPT_OFFICIAL" GPUS="$gpu" \
    bash "$SCR/run_gate1.sh" > "$out/logs/${tag}.log" 2>&1 &
  i=$(( i + 1 ))
  if [ $(( i % NGPU )) -eq 0 ]; then wait; fi   # barrier every NGPU jobs
done
wait
echo "===== ALL_OFFICIAL_EVALS_DONE ($i jobs) ====="