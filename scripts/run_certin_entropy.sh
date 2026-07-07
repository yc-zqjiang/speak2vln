#!/bin/bash
# Re-eval the frozen OFFICIAL GR-DUET on each user's held-out raw + s627-rewrite arm with
# CERTIN_ENTROPY_DUMP=1, to get per-episode action-entropy (the behavioral score b(x)).
# Single-GPU per job (small splits mis-shard under DDP); 4 jobs in parallel across GPUs 0-3.
set -e
C2=/home/kj/GSA_family/contribution2
CKPT=$C2/official_ckpt/gsa_r2r_grduet_finetuned.pt
OUT=$C2/experiments/certin_entropy
USERS=(moira sheldon keith child rachel)

jobs=()
for u in "${USERS[@]}"; do
  jobs+=("$u:raw:$C2/experiments/exp3/${u}_all_s627_test_raw.json")
  jobs+=("$u:rw:$C2/experiments/exp3/${u}_all_s627_test_trained_rewrite.json")
done

i=0
for spec in "${jobs[@]}"; do
  u="${spec%%:*}"; rest="${spec#*:}"; kind="${rest%%:*}"; rew="${rest#*:}"
  gpu=$(( i % 4 ))
  tag="ent_${u}_${kind}"
  echo "[launch gpu$gpu] $tag <- $rew"
  CERTIN_ENTROPY_DUMP=1 REGION=Residential USER_=$u \
    REWRITE="$rew" CKPT="$CKPT" TAG="$tag" GPUS=$gpu OUT="$OUT" \
    bash $C2/scripts/run_gate1.sh > "$OUT/${tag}.log" 2>&1 &
  i=$(( i + 1 ))
  # after launching a wave of 4, wait for them before the next wave
  if (( i % 4 == 0 )); then wait; fi
done
wait
echo "ALL CERTIN ENTROPY EVALS DONE"