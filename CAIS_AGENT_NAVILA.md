# CAIS Agent A: NaVILA Evaluation

## Mission

You are responsible for the NaVILA part of the CAIS experiment.

Scientific question:

```text
Can a target-agent-aware instruction selector keep the NaVILA gain from NavIE
rewrites while reducing the number of episodes broken by rewriting?
```

Known full `val_unseen` anchor:

```text
c00 original SR = 0.3736
c04 order_stop SR = 0.4383
c04 fixed/broke = 264/145
len38 hand gate SR = 0.4410
len38 fixed/broke = 243/119
```

The selector is successful for NaVILA only if it is close to or better than
`c04` and has fewer broke cases than `c04`. A strong result is selector SR
`>= 0.4383` and broke `< 145`.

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
BASE_DATA=$ROOT/experiments/navie_vlnce

WORK=$ROOT/experiments/cais_navila_full
DATA=$ROOT/experiments/cais_navila_datasets

SELECTOR_ARM=navie_vla_cais_navila
SELECTOR_TEXT=$ROOT/experiments/cais_selectors/navie_vla_cais_navila_selector.json
```

## GPU / Chunk Requirement

The full NaVILA baseline reused here was produced with 4 chunks. Keep
`TOTAL_CHUNKS=4` and provide four GPU ids unless you also rerun `c00` with a
different chunk count. If multiple agents run on the same machine, get an
exclusive four-GPU allocation before starting this full command.

The selector text map, if present, must be a JSON object:

```json
{
  "episode_id_or_instruction_id": "selected instruction text"
}
```

## Prepare Dataset Links

Run this first. It creates an agent-local dataset root so you do not race with
other agents.

```bash
ROOT=/home/kj/GSA_family/contribution3
BASE_DATA=$ROOT/experiments/navie_vlnce
DATA=$ROOT/experiments/cais_navila_datasets
mkdir -p "$DATA"

ln -sfn "$BASE_DATA/navie_vla_arms.tsv" "$DATA/navie_vla_arms.tsv"
for arm in navie_vla_c00 navie_vla_c01 navie_vla_c02 navie_vla_c03 navie_vla_c04; do
  ln -sfn "$BASE_DATA/R2R_VLNCE_$arm" "$DATA/R2R_VLNCE_$arm"
done
```

If the selector map exists, prepare its dataset:

```bash
ROOT=/home/kj/GSA_family/contribution3
PY=/home/kj/anaconda3/envs/gsavln/bin/python
SRC=$ROOT/third_party/VLN-CE/data/datasets/R2R_VLNCE_v1-3_preprocessed
DATA=$ROOT/experiments/cais_navila_datasets
SELECTOR_ARM=navie_vla_cais_navila
SELECTOR_TEXT=$ROOT/experiments/cais_selectors/navie_vla_cais_navila_selector.json

if [ -f "$SELECTOR_TEXT" ]; then
  "$PY" "$ROOT/scripts/vlnce_prepare_dataset.py" \
    --src-root "$SRC" \
    --dst-root "$DATA/R2R_VLNCE_$SELECTOR_ARM" \
    --split val_unseen \
    --text-map "$SELECTOR_TEXT" \
    --dump-applied-text "$DATA/${SELECTOR_ARM}_applied_text.json" \
    --require-all
else
  echo "selector map missing: $SELECTOR_TEXT"
fi
```

## Run Full NaVILA Evaluation

This command evaluates `c01-c04`, and also the selector if its text map exists.

```bash
ROOT=/home/kj/GSA_family/contribution3
WORK=$ROOT/experiments/cais_navila_full
DATA=$ROOT/experiments/cais_navila_datasets
SELECTOR_ARM=navie_vla_cais_navila
SELECTOR_TEXT=$ROOT/experiments/cais_selectors/navie_vla_cais_navila_selector.json

mkdir -p "$WORK"
ln -sfn "$ROOT/experiments/navila_navie_c00_c04_4gpu/results_navie_vla_c00" \
  "$WORK/results_navie_vla_c00"

ARMS_TO_RUN="navie_vla_c01 navie_vla_c02 navie_vla_c03 navie_vla_c04"
if [ -f "$SELECTOR_TEXT" ]; then
  ARMS_TO_RUN="$ARMS_TO_RUN $SELECTOR_ARM"
fi

ROOT_DIR="$ROOT" \
DATASET_WORK_ROOT="$DATA" \
WORK_ROOT="$WORK" \
CKPT_PATH=/home/kj/datasets/navila/navila-llama3-8b-8f \
SPLIT=val_unseen \
PREFIX=navie_vla \
PROFILE=vla \
PREPARE=0 \
EPISODE_COUNT=-1 \
TOTAL_CHUNKS=4 \
GPU_IDS=0,1,2,3 \
PORT_BASE=8765 \
ARMS="$ARMS_TO_RUN" \
OVERWRITE=0 \
bash "$ROOT/scripts/run_navie_navila_bridge_eval.sh"
```

If the selector map appears after you already ran `c01-c04`, prepare the selector
dataset, then run only:

```bash
ROOT=/home/kj/GSA_family/contribution3
DATA=$ROOT/experiments/cais_navila_datasets
WORK=$ROOT/experiments/cais_navila_full

ROOT_DIR="$ROOT" \
DATASET_WORK_ROOT="$DATA" \
WORK_ROOT="$WORK" \
CKPT_PATH=/home/kj/datasets/navila/navila-llama3-8b-8f \
SPLIT=val_unseen \
PREFIX=navie_vla \
PROFILE=vla \
PREPARE=0 \
EPISODE_COUNT=-1 \
TOTAL_CHUNKS=4 \
GPU_IDS=0,1,2,3 \
PORT_BASE=8765 \
ARMS="navie_vla_cais_navila" \
OVERWRITE=0 \
bash "$ROOT/scripts/run_navie_navila_bridge_eval.sh"
```

Then recompute the combined summary with all arms:

```bash
ROOT=/home/kj/GSA_family/contribution3
PY=/home/kj/anaconda3/envs/gsavln/bin/python
WORK=$ROOT/experiments/cais_navila_full

"$PY" "$ROOT/scripts/navie_vln_family_summary.py" \
  --raw "$WORK/results_navie_vla_c00" \
  --raw-name navie_vla_c00 \
  --split val_unseen \
  --total-chunks 4 \
  --mode bridge \
  --metrics success spl ndtw distance_to_goal oracle_success \
  --arm "navie_vla_c01=$WORK/results_navie_vla_c01" \
  --arm "navie_vla_c02=$WORK/results_navie_vla_c02" \
  --arm "navie_vla_c03=$WORK/results_navie_vla_c03" \
  --arm "navie_vla_c04=$WORK/results_navie_vla_c04" \
  --arm "navie_vla_cais_navila=$WORK/results_navie_vla_cais_navila" \
  | tee "$WORK/navie_vla_cais_summary.txt"
```

## Required Report Back

Send back exactly this information:

```text
Agent: NaVILA
Split: val_unseen
Work root:
Dataset root:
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
last relevant log lines from `experiments/cais_navila_full/logs/`.
