#!/bin/bash
# NavIE smoke/full experiment on IR2R.
#
# Default is a safe smoke run:
#   bash scripts/run_navie_ir2r_experiment.sh
#
# Full run:
#   PREFIX=navie_full MAXT=0 GPUS=0,1,2,3 bash scripts/run_navie_ir2r_experiment.sh
#
# Outputs:
#   experiments/navie/<PREFIX>_manifest.json
#   experiments/navie/<PREFIX>_cXX.json
#   experiments/navie/<PREFIX>_entropy.json
#   experiments/navie/<PREFIX>_summary.md
set -e

C2=/home/kj/GSA_family/contribution3
PY=${PY:-/home/kj/anaconda3/envs/gsavln/bin/python}
OUT=${OUT:-$C2/experiments/navie}
PREFIX=${PREFIX:-navie_smoke}
SOURCE=${SOURCE:-$C2/experiments/ir2r_user/ir2r_val_unseen.json}
NUM_ENHANCED=${NUM_ENHANCED:-4}
MAXT=${MAXT:-1}
GPUS=${GPUS:-0}
ENTROPY_MARGIN=${ENTROPY_MARGIN:-0.0}
SKIP_CAND_EVAL=${SKIP_CAND_EVAL:-0}
SKIP_SELECTOR_EVAL=${SKIP_SELECTOR_EVAL:-0}
EVAL_ORACLE=${EVAL_ORACLE:-0}

mkdir -p "$OUT"
IFS=',' read -ra GPU_ARR <<< "$GPUS"
if (( ${#GPU_ARR[@]} == 0 )); then
  GPU_ARR=(0)
fi

echo "===== NavIE IR2R experiment | PREFIX=$PREFIX MAXT=$MAXT GPUS=$GPUS ====="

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

echo "===== Build IR2R candidate variants ====="
for row in "${ARMS[@]}"; do
  arm="${row%%$'\t'*}"
  text="${row#*$'\t'}"
  $PY "$C2/scripts/build_ir2r_variant.py" "$text" "$arm"
done

if [[ "$SKIP_CAND_EVAL" != "1" ]]; then
  echo "===== Evaluate candidate arms with entropy dump ====="
  i=0
  for row in "${ARMS[@]}"; do
    arm="${row%%$'\t'*}"
    gpu="${GPU_ARR[$(( i % ${#GPU_ARR[@]} ))]}"
    log="$OUT/eval_${arm}_maxt${MAXT}.log"
    echo "[gpu$gpu] ARM=$arm -> $log"
    (
      CERTIN_ENTROPY_DUMP=1 ARM="$arm" GPU="$gpu" MAXT="$MAXT" \
        bash "$C2/scripts/run_ir2r_eval_arm.sh"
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
  --entropy-margin "$ENTROPY_MARGIN" \
  --output-text "$OUT/${PREFIX}_entropy.json" \
  --oracle-text "$OUT/${PREFIX}_oracle.json"

echo "===== Build selector IR2R variant ====="
$PY "$C2/scripts/build_ir2r_variant.py" "$OUT/${PREFIX}_entropy.json" "${PREFIX}_entropy"

if [[ "$SKIP_SELECTOR_EVAL" != "1" ]]; then
  gpu="${GPU_ARR[0]}"
  log="$OUT/eval_${PREFIX}_entropy_maxt${MAXT}.log"
  echo "[gpu$gpu] ARM=${PREFIX}_entropy -> $log"
  (
    CERTIN_ENTROPY_DUMP=1 ARM="${PREFIX}_entropy" GPU="$gpu" MAXT="$MAXT" \
      bash "$C2/scripts/run_ir2r_eval_arm.sh"
  ) > "$log" 2>&1
fi

if [[ "$EVAL_ORACLE" == "1" ]]; then
  echo "===== Build/evaluate oracle upper-bound variant ====="
  $PY "$C2/scripts/build_ir2r_variant.py" "$OUT/${PREFIX}_oracle.json" "${PREFIX}_oracle"
  gpu="${GPU_ARR[0]}"
  log="$OUT/eval_${PREFIX}_oracle_maxt${MAXT}.log"
  echo "[gpu$gpu] ARM=${PREFIX}_oracle -> $log"
  (
    ARM="${PREFIX}_oracle" GPU="$gpu" MAXT="$MAXT" \
      bash "$C2/scripts/run_ir2r_eval_arm.sh"
  ) > "$log" 2>&1
fi

echo "===== Final summary ====="
$PY "$C2/scripts/navie_select_candidates.py" \
  --manifest "$MAN" \
  --entropy-margin "$ENTROPY_MARGIN" \
  --output-text "$OUT/${PREFIX}_entropy.json" \
  --oracle-text "$OUT/${PREFIX}_oracle.json" \
  --selected-arm "${PREFIX}_entropy" \
  --summary "$OUT/${PREFIX}_summary.md"

echo "===== done: $OUT/${PREFIX}_summary.md ====="
