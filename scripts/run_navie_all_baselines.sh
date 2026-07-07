#!/bin/bash
# Unified NavIE-v2 validation entrypoint for the contribution3 workspace.
#
# Defaults are conservative:
#   ACTION=summary  recomputes/prints summaries from existing outputs only.
#   ACTION=prepare  regenerates NavIE VLN-CE dataset variants.
#   ACTION=smoke    runs small paired evaluations where supported.
#   ACTION=full     runs full evaluations. Use explicitly.
#
# Select baselines with BASELINES="vlnce navila uninavid r2r".
set -euo pipefail

ROOT_DIR=${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
PY=${PY:-/home/kj/anaconda3/envs/gsavln/bin/python}
ACTION=${ACTION:-summary}
BASELINES=${BASELINES:-"vlnce navila uninavid r2r"}
PREFIX=${PREFIX:-navie_vla}
PROFILE=${PROFILE:-vla}

has_baseline() {
  local needle=$1
  case " $BASELINES " in
    *" $needle "*) return 0 ;;
    *) return 1 ;;
  esac
}

summarize_vlnce_smoke() {
  "$PY" "$ROOT_DIR/scripts/navie_vln_family_summary.py" \
    --raw "$ROOT_DIR/experiments/navie_vlnce_smoke50/results_${PREFIX}_c00" \
    --raw-name "${PREFIX}_c00" \
    --split val_unseen \
    --mode official \
    --metrics success spl ndtw distance_to_goal oracle_success \
    --arm "${PREFIX}_c01=$ROOT_DIR/experiments/navie_vlnce_smoke50/results_${PREFIX}_c01" \
    --arm "${PREFIX}_c02=$ROOT_DIR/experiments/navie_vlnce_smoke50/results_${PREFIX}_c02" \
    --arm "${PREFIX}_c03=$ROOT_DIR/experiments/navie_vlnce_smoke50/results_${PREFIX}_c03" \
    --arm "${PREFIX}_c04=$ROOT_DIR/experiments/navie_vlnce_smoke50/results_${PREFIX}_c04"
}

summarize_navila_full() {
  "$PY" "$ROOT_DIR/scripts/navie_vln_family_summary.py" \
    --raw "$ROOT_DIR/experiments/navila_navie_c00_c04_4gpu/results_${PREFIX}_c00" \
    --raw-name "${PREFIX}_c00" \
    --split val_unseen \
    --total-chunks 4 \
    --mode bridge \
    --metrics success spl ndtw distance_to_goal oracle_success \
    --arm "${PREFIX}_c04=$ROOT_DIR/experiments/navila_navie_c00_c04_4gpu/results_${PREFIX}_c04"
}

summarize_uninavid_smoke() {
  "$PY" "$ROOT_DIR/scripts/navie_vln_family_summary.py" \
    --raw "$ROOT_DIR/experiments/uninavid_navie_smoke20/results_${PREFIX}_c00" \
    --raw-name "${PREFIX}_c00" \
    --split val_unseen \
    --total-chunks 1 \
    --mode bridge \
    --metrics success spl ndtw distance_to_goal oracle_success \
    --arm "${PREFIX}_c03=$ROOT_DIR/experiments/uninavid_navie_smoke20/results_${PREFIX}_c03" \
    --arm "${PREFIX}_c04=$ROOT_DIR/experiments/uninavid_navie_smoke20/results_${PREFIX}_c04"
}

summary_action() {
  if has_baseline vlnce; then
    echo "===== VLN-CE official smoke summary ====="
    summarize_vlnce_smoke
  fi
  if has_baseline navila; then
    echo "===== NaVILA full c00-vs-c04 summary ====="
    summarize_navila_full
  fi
  if has_baseline uninavid; then
    echo "===== Uni-NaVid smoke summary ====="
    summarize_uninavid_smoke
  fi
  if has_baseline r2r; then
    echo "===== R2R / GR-DUET full boundary summary ====="
    sed -n '1,80p' "$ROOT_DIR/experiments/navie_r2r/navie_r2r_full_summary.md"
  fi
}

prepare_action() {
  ROOT_DIR="$ROOT_DIR" WORK_ROOT="$ROOT_DIR/experiments/navie_vlnce" \
    PREFIX="$PREFIX" PROFILE="$PROFILE" NUM_ENHANCED=4 \
    bash "$ROOT_DIR/scripts/run_navie_vlnce_prepare.sh"
}

smoke_action() {
  if has_baseline vlnce; then
    ROOT_DIR="$ROOT_DIR" WORK_ROOT="$ROOT_DIR/experiments/navie_vlnce_smoke50" \
      EPISODE_LIMIT=50 EPISODE_COUNT=50 OVERWRITE=${OVERWRITE:-0} \
      ARMS="${PREFIX}_c00 ${PREFIX}_c01 ${PREFIX}_c02 ${PREFIX}_c03 ${PREFIX}_c04" \
      PREFIX="$PREFIX" PROFILE="$PROFILE" \
      bash "$ROOT_DIR/scripts/run_navie_vlnce_eval.sh"
  fi
  if has_baseline navila; then
    ROOT_DIR="$ROOT_DIR" DATASET_WORK_ROOT="$ROOT_DIR/experiments/navie_vlnce_navila_smoke20" \
      WORK_ROOT="$ROOT_DIR/experiments/navila_navie_smoke20" \
      EPISODE_LIMIT=20 EPISODE_COUNT=-1 TOTAL_CHUNKS=1 GPU_IDS=${GPU_IDS:-0} \
      ARMS="${PREFIX}_c00 ${PREFIX}_c03 ${PREFIX}_c04" OVERWRITE=${OVERWRITE:-0} \
      PREFIX="$PREFIX" PROFILE="$PROFILE" \
      bash "$ROOT_DIR/scripts/run_navie_navila_bridge_eval.sh"
  fi
  if has_baseline uninavid; then
    ROOT_DIR="$ROOT_DIR" DATASET_WORK_ROOT="$ROOT_DIR/experiments/navie_vlnce_uninavid_smoke20" \
      WORK_ROOT="$ROOT_DIR/experiments/uninavid_navie_smoke20" \
      EPISODE_LIMIT=20 EPISODE_COUNT=-1 TOTAL_CHUNKS=1 GPU_IDS=${GPU_IDS:-0} \
      ARMS="${PREFIX}_c00 ${PREFIX}_c03 ${PREFIX}_c04" OVERWRITE=${OVERWRITE:-0} \
      PREFIX="$PREFIX" PROFILE="$PROFILE" \
      bash "$ROOT_DIR/scripts/run_navie_uninavid_bridge_eval.sh"
  fi
  if has_baseline r2r; then
    C2="$ROOT_DIR" PREFIX=navie_r2r_smoke MAXE=${MAXE:-200} GPUS=${GPU_IDS:-0} \
      bash "$ROOT_DIR/scripts/run_navie_r2r_experiment.sh"
  fi
}

full_action() {
  if has_baseline vlnce; then
    ROOT_DIR="$ROOT_DIR" WORK_ROOT="$ROOT_DIR/experiments/navie_vlnce_full_eval" \
      EPISODE_LIMIT=0 EPISODE_COUNT=-1 OVERWRITE=${OVERWRITE:-0} \
      ARMS="${PREFIX}_c00 ${PREFIX}_c04" \
      PREFIX="$PREFIX" PROFILE="$PROFILE" \
      bash "$ROOT_DIR/scripts/run_navie_vlnce_eval.sh"
  fi
  if has_baseline navila; then
    ROOT_DIR="$ROOT_DIR" DATASET_WORK_ROOT="$ROOT_DIR/experiments/navie_vlnce" \
      WORK_ROOT="$ROOT_DIR/experiments/navila_navie_c00_c04_4gpu" \
      PREPARE=0 EPISODE_COUNT=-1 TOTAL_CHUNKS=4 GPU_IDS=${GPU_IDS:-0,1,2,3} \
      ARMS="${PREFIX}_c00 ${PREFIX}_c04" OVERWRITE=${OVERWRITE:-0} \
      PREFIX="$PREFIX" PROFILE="$PROFILE" \
      bash "$ROOT_DIR/scripts/run_navie_navila_bridge_eval.sh"
  fi
  if has_baseline uninavid; then
    ROOT_DIR="$ROOT_DIR" DATASET_WORK_ROOT="$ROOT_DIR/experiments/navie_vlnce" \
      WORK_ROOT="$ROOT_DIR/experiments/uninavid_navie_full" \
      PREPARE=0 EPISODE_COUNT=-1 TOTAL_CHUNKS=4 GPU_IDS=${GPU_IDS:-0,1,2,3} \
      ARMS="${PREFIX}_c00 ${PREFIX}_c04" OVERWRITE=${OVERWRITE:-0} \
      PREFIX="$PREFIX" PROFILE="$PROFILE" \
      bash "$ROOT_DIR/scripts/run_navie_uninavid_bridge_eval.sh"
  fi
  if has_baseline r2r; then
    C2="$ROOT_DIR" PREFIX=navie_r2r_full MAXE=0 GPUS=${GPU_IDS:-0,1,2,3} \
      bash "$ROOT_DIR/scripts/run_navie_r2r_experiment.sh"
  fi
}

case "$ACTION" in
  summary) summary_action ;;
  prepare) prepare_action ;;
  smoke) smoke_action ;;
  full) full_action ;;
  *)
    echo "unknown ACTION=$ACTION; expected summary, prepare, smoke, or full" >&2
    exit 2
    ;;
esac
