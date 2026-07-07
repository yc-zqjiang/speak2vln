#!/bin/bash
# Build NavIE-v2 VLN-CE dataset variants.
#
# This is dataset preparation only; it rewrites instruction_text and
# instruction_tokens so the outputs can be used by official VLN-CE, NaVILA, and
# Uni-NaVid bridge evaluators.
set -euo pipefail

ROOT_DIR=${ROOT_DIR:-/home/kj/GSA_family/contribution3}
VLNCE_ROOT=${VLNCE_ROOT:-$ROOT_DIR/third_party/VLN-CE}
PY_BIN=${PY_BIN:-/home/kj/anaconda3/envs/gsavln/bin/python}

SPLIT=${SPLIT:-val_unseen}
SRC_DATASET_ROOT=${SRC_DATASET_ROOT:-$VLNCE_ROOT/data/datasets/R2R_VLNCE_v1-3_preprocessed}
WORK_ROOT=${WORK_ROOT:-$ROOT_DIR/experiments/navie_vlnce}
PREFIX=${PREFIX:-navie_vla}
PROFILE=${PROFILE:-vla}
NUM_ENHANCED=${NUM_ENHANCED:-4}
LIMIT=${LIMIT:-0}
EPISODE_LIMIT=${EPISODE_LIMIT:-0}

mkdir -p "$WORK_ROOT"

CLEAN_MAP="$WORK_ROOT/${SPLIT}_clean_text.json"
RAW_DATASET="$WORK_ROOT/R2R_VLNCE_raw"
MANIFEST="$WORK_ROOT/${PREFIX}_manifest.json"
CANDIDATES="$WORK_ROOT/${PREFIX}_candidates.json"
ARM_INDEX="$WORK_ROOT/${PREFIX}_arms.tsv"
SAMPLES="$WORK_ROOT/${PREFIX}_samples.txt"

echo "== Build raw dataset copy + clean text map =="
PREPARE_ARGS=()
if [ "$EPISODE_LIMIT" != "0" ]; then
  PREPARE_ARGS+=(--episode-limit "$EPISODE_LIMIT")
fi
"$PY_BIN" "$ROOT_DIR/scripts/vlnce_prepare_dataset.py" \
  --src-root "$SRC_DATASET_ROOT" \
  --dst-root "$RAW_DATASET" \
  --split "$SPLIT" \
  --dump-clean-text "$CLEAN_MAP" \
  "${PREPARE_ARGS[@]}"

echo "== Generate NavIE candidates profile=$PROFILE prefix=$PREFIX =="
GEN_ARGS=(
  "$ROOT_DIR/scripts/navie_generate_candidates.py"
  --source "$CLEAN_MAP"
  --out-dir "$WORK_ROOT"
  --arm-prefix "$PREFIX"
  --profile "$PROFILE"
  --num-enhanced "$NUM_ENHANCED"
)
if [ "$LIMIT" != "0" ]; then
  GEN_ARGS+=(--limit "$LIMIT")
fi
"$PY_BIN" "${GEN_ARGS[@]}"

"$PY_BIN" - "$MANIFEST" > "$ARM_INDEX" <<'PY'
import json
import sys

manifest = json.load(open(sys.argv[1]))
for arm in manifest["arms"]:
    print("\t".join([arm["arm"], str(arm["idx"]), arm["label"], arm["text_json"]]))
PY

echo "== Build dataset variants =="
while IFS=$'\t' read -r arm idx label text_json; do
  dataset_root="$WORK_ROOT/R2R_VLNCE_${arm}"
  applied="$WORK_ROOT/${arm}_applied_text.json"
  echo "arm=$arm label=$label dataset=$dataset_root"
  "$PY_BIN" "$ROOT_DIR/scripts/vlnce_prepare_dataset.py" \
    --src-root "$SRC_DATASET_ROOT" \
    --dst-root "$dataset_root" \
    --split "$SPLIT" \
    --text-map "$text_json" \
    --dump-applied-text "$applied" \
    "${PREPARE_ARGS[@]}"
done < "$ARM_INDEX"

"$PY_BIN" - "$CANDIDATES" > "$SAMPLES" <<'PY'
import json
import sys

records = json.load(open(sys.argv[1]))
for idx, (episode_id, rec) in enumerate(records.items()):
    if idx >= 8:
        break
    print(f"[{episode_id}] source: {rec['source']}")
    for cand in rec["candidates"]:
        changed = cand["used_text"].strip().lower() != rec["source"].strip().lower()
        passed = cand["audit"].get("passed", False)
        print(f"  c{cand['idx']:02d} {cand['label']} passed={passed} changed={changed}: {cand['used_text']}")
    print()
PY

echo "manifest: $MANIFEST"
echo "arms:     $ARM_INDEX"
echo "samples:  $SAMPLES"
