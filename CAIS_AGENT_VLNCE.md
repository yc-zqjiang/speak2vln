# CAIS Agent C: Official VLN-CE Evaluation

## Mission

You are responsible for the official VLN-CE / R2R-CE baseline part of the CAIS
experiment.

Scientific question:

```text
Can a target-agent-aware instruction selector avoid the negative transfer that
VLA-oriented rewrites cause on the official VLN-CE baseline?
```

Known full `val_unseen` anchor:

```text
c00 original SR = 0.3013
c04 order_stop SR = 0.2844
c04 fixed/broke = 183/214
```

The selector is successful for VLN-CE if it avoids the `c04` drop and preserves
or improves over `c00`. A strong result is selector SR `>= 0.3013` with fewer
broke cases than `c04`.

## Non-Negotiable Rules

1. Do not tune thresholds, prompts, margins, or selector weights on
   `val_unseen`.
2. Do not read `val_unseen` success labels before the selector text map has
   already been generated.
3. Do not use `val_unseen` reference paths, shortest paths, or GT trajectories
   for candidate selection.
4. Reuse the existing `c00` result as the official raw baseline.
5. Report paired `fixed` and `broke`, not only aggregate success.
6. Do not use `OVERWRITE=1` unless the coordinator explicitly asks.

## Paths

```bash
ROOT=/home/kj/GSA_family/contribution3
PY=/home/kj/anaconda3/envs/gsavln/bin/python
SRC=$ROOT/third_party/VLN-CE/data/datasets/R2R_VLNCE_v1-3_preprocessed

WORK=$ROOT/experiments/cais_vlnce_full

SELECTOR_ARM=navie_vla_cais_vlnce
SELECTOR_TEXT=$ROOT/experiments/cais_selectors/navie_vla_cais_vlnce_selector.json
```

The official VLN-CE script expects datasets under `WORK_ROOT`, so this agent
uses `WORK` as both the result root and dataset root.

## GPU Requirement

Official VLN-CE does not depend on bridge chunk filenames, so `GPU_IDS` can be
changed by the coordinator if GPUs are scarce. Do not overlap GPU ids with other
agents unless the coordinator explicitly allows shared scheduling.

The selector text map, if present, must be a JSON object:

```json
{
  "episode_id_or_instruction_id": "selected instruction text"
}
```

## Prepare c01-c04 Datasets

The full run command below uses `PREPARE=1`, so it will prepare the standard
`c00-c04` datasets under `WORK`. You do not need a separate data-link step for
the standard arms.

If the selector map exists, prepare its dataset before the full run:

```bash
ROOT=/home/kj/GSA_family/contribution3
PY=/home/kj/anaconda3/envs/gsavln/bin/python
SRC=$ROOT/third_party/VLN-CE/data/datasets/R2R_VLNCE_v1-3_preprocessed
WORK=$ROOT/experiments/cais_vlnce_full
SELECTOR_ARM=navie_vla_cais_vlnce
SELECTOR_TEXT=$ROOT/experiments/cais_selectors/navie_vla_cais_vlnce_selector.json

mkdir -p "$WORK"
if [ -f "$SELECTOR_TEXT" ]; then
  "$PY" "$ROOT/scripts/vlnce_prepare_dataset.py" \
    --src-root "$SRC" \
    --dst-root "$WORK/R2R_VLNCE_$SELECTOR_ARM" \
    --split val_unseen \
    --text-map "$SELECTOR_TEXT" \
    --dump-applied-text "$WORK/${SELECTOR_ARM}_applied_text.json" \
    --require-all
else
  echo "selector map missing: $SELECTOR_TEXT"
fi
```

## Run Full Official VLN-CE Evaluation

This command evaluates `c01-c04`, and also the selector if its text map exists.

```bash
ROOT=/home/kj/GSA_family/contribution3
WORK=$ROOT/experiments/cais_vlnce_full
SELECTOR_ARM=navie_vla_cais_vlnce
SELECTOR_TEXT=$ROOT/experiments/cais_selectors/navie_vla_cais_vlnce_selector.json

mkdir -p "$WORK"
ln -sfn "$ROOT/experiments/navie_vlnce_full_c00_c04_independent/results_navie_vla_c00" \
  "$WORK/results_navie_vla_c00"

ARMS_TO_RUN="navie_vla_c01 navie_vla_c02 navie_vla_c03 navie_vla_c04"
if [ -f "$SELECTOR_TEXT" ]; then
  ARMS_TO_RUN="$ARMS_TO_RUN $SELECTOR_ARM"
fi

ROOT_DIR="$ROOT" \
WORK_ROOT="$WORK" \
SPLIT=val_unseen \
PREFIX=navie_vla \
PROFILE=vla \
PREPARE=1 \
EPISODE_LIMIT=0 \
EPISODE_COUNT=-1 \
GPU_IDS="[0,1,2,3]" \
NUM_ENVIRONMENTS=1 \
ARMS="$ARMS_TO_RUN" \
OVERWRITE=0 \
bash "$ROOT/scripts/run_navie_vlnce_eval.sh"
```

If the selector map appears after you already ran `c01-c04`, prepare the selector
dataset, then run only:

```bash
ROOT=/home/kj/GSA_family/contribution3
WORK=$ROOT/experiments/cais_vlnce_full

ROOT_DIR="$ROOT" \
WORK_ROOT="$WORK" \
SPLIT=val_unseen \
PREFIX=navie_vla \
PROFILE=vla \
PREPARE=0 \
EPISODE_LIMIT=0 \
EPISODE_COUNT=-1 \
GPU_IDS="[0,1,2,3]" \
NUM_ENVIRONMENTS=1 \
ARMS="navie_vla_cais_vlnce" \
OVERWRITE=0 \
bash "$ROOT/scripts/run_navie_vlnce_eval.sh"
```

Then recompute the combined summary with all arms:

```bash
ROOT=/home/kj/GSA_family/contribution3
PY=/home/kj/anaconda3/envs/gsavln/bin/python
WORK=$ROOT/experiments/cais_vlnce_full

"$PY" "$ROOT/scripts/navie_vln_family_summary.py" \
  --raw "$WORK/results_navie_vla_c00" \
  --raw-name navie_vla_c00 \
  --split val_unseen \
  --mode official \
  --metrics success spl ndtw distance_to_goal oracle_success \
  --arm "navie_vla_c01=$WORK/results_navie_vla_c01" \
  --arm "navie_vla_c02=$WORK/results_navie_vla_c02" \
  --arm "navie_vla_c03=$WORK/results_navie_vla_c03" \
  --arm "navie_vla_c04=$WORK/results_navie_vla_c04" \
  --arm "navie_vla_cais_vlnce=$WORK/results_navie_vla_cais_vlnce" \
  | tee "$WORK/navie_vla_cais_vlnce_summary.txt"
```

## Required Report Back

Send back exactly this information:

```text
Agent: Official VLN-CE
Split: val_unseen
Work root:
Selector map present: yes/no
Arms evaluated:
Summary path:

Main table:
  c00:
  c01:
  c02:
  c03:
  c04:
  selector:

Best non-oracle arm:
Selector vs c00 fixed/broke:
Selector vs c04 interpretation:
Failures or missing files:
One-paragraph interpretation:
```

If a run fails, include the failing command, the missing file if any, and the
last relevant log lines from `experiments/cais_vlnce_full/results_<arm>/eval.log`.
