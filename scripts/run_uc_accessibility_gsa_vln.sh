#!/bin/bash
# Minimal closed-loop runner for synthetic accessibility-oriented GSA-VLN arms.
# Scope: GR-DUET only, official checkpoint + NO_MEMORY=1.
set -euo pipefail

C2=/home/kj/GSA_family/contribution3
PY_BIN=${PY_BIN:-/home/kj/anaconda3/envs/gsavln/bin/python}
UC=$C2/experiments/universal_converger/gsa_vln
USER_LIST=${USER_LIST:-"child keith moira rachel sheldon"}
VARIANT_LIST=${VARIANT_LIST:-"l2_like fragmented self_correction ambiguous_or_missing"}
ARM_LIST=${ARM_LIST:-"prompt_rewrite universal_converger"}
EVAL_GPU=${EVAL_GPU:-0}
INFER_GPU=${INFER_GPU:-0}
FORCE=${FORCE:-0}
FORCE_EVAL=${FORCE_EVAL:-0}

mkdir -p "$UC/logs" "$UC/reports" "$UC/accessibility"

force_arg=()
if [ "$FORCE" = "1" ]; then
  force_arg=(--force)
fi

CUDA_VISIBLE_DEVICES=$INFER_GPU "$PY_BIN" "$C2/scripts/uc_accessibility_data.py" \
  --users $USER_LIST "${force_arg[@]}" \
  2>&1 | tee "$UC/logs/accessibility_data.log"

CUDA_VISIBLE_DEVICES=$INFER_GPU "$PY_BIN" "$C2/scripts/uc_accessibility_infer.py" \
  --users $USER_LIST --variants $VARIANT_LIST --arms $ARM_LIST "${force_arg[@]}" \
  2>&1 | tee "$UC/logs/accessibility_infer.log"

for user in $USER_LIST; do
  for variant in $VARIANT_LIST; do
    for arm in $ARM_LIST; do
      tag="access_${user}_${variant}_${arm}"
      pe="$UC/per_ep_canon_${tag}/Validation_Residential_User_${user}.json"
      if [ "$FORCE_EVAL" = "1" ] || [ ! -f "$pe" ]; then
        USER_=$user \
        TAG=$tag \
        REWRITE="$UC/rewrites/${tag}.json" \
        GPUS=$EVAL_GPU \
        NO_MEMORY=1 \
        CKPT="$C2/official_ckpt/gsa_r2r_grduet_finetuned.pt" \
        bash "$C2/scripts/run_uc_eval.sh" \
          2>&1 | tee "$UC/logs/access_eval_${tag}.log"
      else
        echo "eval exists, skipping: $pe"
      fi
    done
  done
done

"$PY_BIN" "$C2/scripts/uc_accessibility_summary.py" \
  --users $USER_LIST --variants $VARIANT_LIST --arms $ARM_LIST \
  2>&1 | tee "$UC/logs/accessibility_summary.log"
