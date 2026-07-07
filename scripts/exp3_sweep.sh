#!/bin/bash
# HELDOUT rotation x multi-seed, MODE=all (per-user adaptation). 5 users x 3 seeds
# = 15 runs across 4 GPUs (round-robin). Each run: train->infer->eval->compare.
cd /home/kj/GSA_family/contribution2
rm -f experiments/exp3/results.tsv
USERS="moira sheldon keith child rachel"
SEEDS="627 628 629"
combos=()
for u in $USERS; do for s in $SEEDS; do combos+=("$u:$s"); done; done
for g in 0 1 2 3; do
(
  i=0
  for c in "${combos[@]}"; do
    if [ $(( i % 4 )) -eq $g ]; then
      u=${c%:*}; s=${c#*:}
      echo "[gpu$g] START $u seed$s ($(date +%H:%M:%S))"
      HELDOUT=$u MODE=all SEED=$s GPUS=$g bash scripts/exp3_run_mode.sh \
        > experiments/exp3/sweep_${u}_s${s}.log 2>&1 && echo "[gpu$g] OK $u s$s" || echo "[gpu$g] FAIL $u s$s"
    fi
    i=$((i+1))
  done
) &
done
wait
echo "===== ALL SWEEP DONE ====="
/home/kj/anaconda3/envs/gsavln/bin/python scripts/exp3_aggregate.py
