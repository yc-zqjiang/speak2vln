#!/bin/bash
# NavIE experiment on classic R2R official splits.
#
# Smoke:
#   bash scripts/run_navie_r2r_experiment.sh
#
# Full val_unseen:
#   PREFIX=navie_r2r_full MAXE=0 GPUS=0,1,2,3 bash scripts/run_navie_r2r_experiment.sh
set -e

C2=/home/kj/GSA_family/contribution2
PY=${PY:-/home/kj/anaconda3/envs/gsavln/bin/python}
OUT=${OUT:-$C2/experiments/navie_r2r}
EVAL_ROOT=${EVAL_ROOT:-$OUT/eval}
PREFIX=${PREFIX:-navie_r2r_smoke}
SOURCE=${SOURCE:-$C2/gr_duet_src/datasets/R2R/annotations/R2R_val_unseen.json}
SPLIT=${SPLIT:-val_unseen}
NUM_ENHANCED=${NUM_ENHANCED:-4}
MAXE=${MAXE:-200}
GPUS=${GPUS:-0}
ENTROPY_MARGIN=${ENTROPY_MARGIN:-0.0}
NO_MEMORY=${NO_MEMORY:-1}
SKIP_CAND_EVAL=${SKIP_CAND_EVAL:-0}
SKIP_SELECTOR_EVAL=${SKIP_SELECTOR_EVAL:-0}

mkdir -p "$OUT" "$EVAL_ROOT"
IFS=',' read -ra GPU_ARR <<< "$GPUS"
if (( ${#GPU_ARR[@]} == 0 )); then
  GPU_ARR=(0)
fi

echo "===== NavIE R2R official | PREFIX=$PREFIX SPLIT=$SPLIT MAXE=$MAXE GPUS=$GPUS ====="

$PY "$C2/scripts/navie_generate_candidates.py" \
  --source "$SOURCE" \
  --out-dir "$OUT" \
  --arm-prefix "$PREFIX" \
  --num-enhanced "$NUM_ENHANCED"

MAN="$OUT/${PREFIX}_manifest.json"
mapfile -t ARMS < <($PY - "$MAN" <<'PY'
import json, sys
m=json.load(open(sys.argv[1]))
for a in m["arms"]:
    print(a["arm"] + "\t" + a["text_json"])
PY
)

if [[ "$SKIP_CAND_EVAL" != "1" ]]; then
  echo "===== Evaluate R2R candidate arms ====="
  i=0
  for row in "${ARMS[@]}"; do
    arm="${row%%$'\t'*}"
    text="${row#*$'\t'}"
    gpu="${GPU_ARR[$(( i % ${#GPU_ARR[@]} ))]}"
    log="$OUT/eval_${arm}_${SPLIT}_maxe${MAXE}.log"
    echo "[gpu$gpu] ARM=$arm -> $log"
    (
      ARM="$arm" REWRITE="$text" GPU="$gpu" SPLIT="$SPLIT" MAXE="$MAXE" \
        OUT_ROOT="$EVAL_ROOT" NO_MEMORY="$NO_MEMORY" \
        bash "$C2/scripts/run_r2r_official_eval_arm.sh"
    ) > "$log" 2>&1 &
    i=$(( i + 1 ))
    if (( i % ${#GPU_ARR[@]} == 0 )); then
      wait
    fi
  done
  wait
fi

echo "===== Select entropy/oracle candidate text ====="
$PY "$C2/scripts/navie_select_candidates.py" \
  --manifest "$MAN" \
  --eval-root "$EVAL_ROOT" \
  --entropy-margin "$ENTROPY_MARGIN" \
  --output-text "$OUT/${PREFIX}_entropy.json" \
  --oracle-text "$OUT/${PREFIX}_oracle.json"

if [[ "$SKIP_SELECTOR_EVAL" != "1" ]]; then
  gpu="${GPU_ARR[0]}"
  log="$OUT/eval_${PREFIX}_entropy_${SPLIT}_maxe${MAXE}.log"
  echo "[gpu$gpu] ARM=${PREFIX}_entropy -> $log"
  (
    ARM="${PREFIX}_entropy" REWRITE="$OUT/${PREFIX}_entropy.json" GPU="$gpu" \
      SPLIT="$SPLIT" MAXE="$MAXE" OUT_ROOT="$EVAL_ROOT" NO_MEMORY="$NO_MEMORY" \
      bash "$C2/scripts/run_r2r_official_eval_arm.sh"
  ) > "$log" 2>&1
fi

echo "===== Final summary ====="
$PY "$C2/scripts/navie_select_candidates.py" \
  --manifest "$MAN" \
  --eval-root "$EVAL_ROOT" \
  --entropy-margin "$ENTROPY_MARGIN" \
  --output-text "$OUT/${PREFIX}_entropy.json" \
  --oracle-text "$OUT/${PREFIX}_oracle.json" \
  --selected-arm "${PREFIX}_entropy" \
  --summary "$OUT/${PREFIX}_summary.md"

echo "===== done: $OUT/${PREFIX}_summary.md ====="
