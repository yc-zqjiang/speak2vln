# NavIE Three-Agent Experiment Guide

This guide coordinates three execution agents for the next NavIE experiments:

- Agent A: NaVILA bridge evaluation
- Agent B: Uni-NaVid bridge evaluation
- Agent C: official VLN-CE / R2R-CE baseline evaluation

The scientific goal is not to prove that one universal rewrite is best. The goal
is to test whether a target-agent-aware, world-grounded selector can keep the
benefits of NavIE rewrites while reducing negative transfer across frozen
navigation agents.

## Core Hypothesis

Frozen navigation agents have different instruction-interface preferences.
Therefore:

```text
universal rewrite rule < target-agent-aware selector < oracle candidate choice
```

The selector must be evaluated without using `val_unseen` success labels,
oracle success labels, or `val_unseen` reference paths for candidate selection.

## Shared Rules

All agents must follow these rules.

1. Do not tune thresholds, margins, prompts, or selector weights on
   `val_unseen`.
2. Do not read `val_unseen` success labels before producing the final selected
   instruction map.
3. Do not use `val_unseen` reference paths, shortest paths, or GT trajectories
   during selection.
4. Use `val_seen` only for dev, threshold selection, and ablations.
5. Treat `c00` as the official instruction baseline. It may only be whitespace
   normalized.
6. Report paired `fixed` and `broke`, not only aggregate success.
7. Use unique `WORK_ROOT`, `DATASET_WORK_ROOT`, GPU IDs, and port ranges when
   running concurrently.
8. Do not overwrite existing completed experiments unless explicitly requested.

## Shared Candidate Arms

The existing VLA candidate set is:

```text
navie_vla_c00 = original
navie_vla_c01 = goal_stop
navie_vla_c02 = then_sequence
navie_vla_c03 = follow_order
navie_vla_c04 = order_stop
navie_vla_gate_len38 = old hand gate, NaVILA-specific diagnostic only
```

When a new selector is available, use this naming convention:

```text
navie_vla_wm_selector
```

The selector text map should be:

```text
experiments/world_model_navie/navie_vla_wm_selector.json
```

It must be a JSON map:

```json
{
  "episode_id": "selected instruction text"
}
```

## Coordinator Step

Before the three agents start, the coordinator should decide:

```text
SPLIT=val_unseen
PREFIX=navie_vla
PROFILE=vla
ARMS="navie_vla_c01 navie_vla_c02 navie_vla_c03 navie_vla_c04"
```

If `navie_vla_wm_selector` has already been generated, append it:

```text
ARMS="navie_vla_c01 navie_vla_c02 navie_vla_c03 navie_vla_c04 navie_vla_wm_selector"
```

Use non-overlapping GPUs. Example for a four-GPU machine:

```text
NaVILA:    GPU_IDS=0,1  PORT_BASE=8765
Uni-NaVid: GPU_IDS=2,3  PORT_BASE=8865
VLN-CE:    run after the bridge jobs, or assign a separate GPU if available
```

Full NaVILA and Uni-NaVid bridge runs are GPU-heavy. If GPU capacity is limited,
run all three agents in smoke mode first, then schedule full runs.

## Reuse Existing c00 Baselines

Do not rerun `navie_vla_c00` unless the dataset, evaluator, or checkpoint has
changed. The `c00` baselines have already been run many times and should be
reused as the raw anchor.

Known full baseline result directories:

```text
NaVILA:
  experiments/navila_navie_c00_c04_4gpu/results_navie_vla_c00

Uni-NaVid:
  experiments/uninavid_navie_full_c00_c04_3gpu_independent/results_navie_vla_c00

Official VLN-CE:
  experiments/navie_vlnce_full_c00_c04_independent/results_navie_vla_c00
```

Known smoke baseline result directories:

```text
NaVILA:
  experiments/navila_navie_smoke20/results_navie_vla_c00

Uni-NaVid:
  experiments/uninavid_navie_smoke20/results_navie_vla_c00

Official VLN-CE:
  experiments/navie_vlnce_smoke50/results_navie_vla_c00
```

The existing run scripts expect the raw arm at
`$WORK_ROOT/results_navie_vla_c00` when they build the summary. Before running
new arms in a fresh `WORK_ROOT`, create a symlink to the existing c00 result:

```bash
ROOT=/home/kj/GSA_family/contribution3
WORK=$ROOT/experiments/<new_work_root>
mkdir -p "$WORK"
ln -sfn "$ROOT/experiments/<existing_baseline_root>/results_navie_vla_c00" \
  "$WORK/results_navie_vla_c00"
```

Then run only the non-c00 arms:

```text
ARMS="navie_vla_c01 navie_vla_c02 navie_vla_c03 navie_vla_c04"
```

If only the selector needs evaluation, use:

```text
ARMS="navie_vla_wm_selector"
```

## Optional Selector Dataset Preparation

Only run this if `experiments/world_model_navie/navie_vla_wm_selector.json`
exists.

Each agent can prepare its own dataset root to avoid write races:

```bash
ROOT=/home/kj/GSA_family/contribution3
PY=/home/kj/anaconda3/envs/gsavln/bin/python
SRC=$ROOT/third_party/VLN-CE/data/datasets/R2R_VLNCE_v1-3_preprocessed
TEXT=$ROOT/experiments/world_model_navie/navie_vla_wm_selector.json
OUT=$ROOT/experiments/navie_vlnce_selector_shared/R2R_VLNCE_navie_vla_wm_selector

$PY $ROOT/scripts/vlnce_prepare_dataset.py \
  --src-root "$SRC" \
  --dst-root "$OUT" \
  --split val_unseen \
  --text-map "$TEXT" \
  --dump-applied-text "$ROOT/experiments/navie_vlnce_selector_shared/navie_vla_wm_selector_applied_text.json" \
  --require-all
```

For bridge evaluators, set:

```text
DATASET_WORK_ROOT=/home/kj/GSA_family/contribution3/experiments/navie_vlnce_selector_shared
```

For official VLN-CE, the current script expects datasets under `WORK_ROOT`, so
Agent C should either use its own `WORK_ROOT` and prepare all arms there, or
copy/symlink the selector dataset into its evaluation work root.

## Agent A: NaVILA

### Responsibility

Evaluate the same NavIE arms on NaVILA and report whether the selector preserves
the known `c04` gain while reducing broke cases.

Known baseline to keep in mind:

```text
c00 success = 0.3736
c04 success = 0.4383
c04 fixed/broke = 264/145
```

### Smoke Command

```bash
ROOT=/home/kj/GSA_family/contribution3
WORK=$ROOT/experiments/navila_navie_wm_smoke20
mkdir -p "$WORK"
ln -sfn "$ROOT/experiments/navila_navie_smoke20/results_navie_vla_c00" \
  "$WORK/results_navie_vla_c00"

ROOT_DIR="$ROOT" \
DATASET_WORK_ROOT="$ROOT/experiments/navie_vlnce_navila_smoke20" \
WORK_ROOT="$WORK" \
CKPT_PATH=/home/kj/datasets/navila/navila-llama3-8b-8f \
SPLIT=val_unseen \
PREFIX=navie_vla \
PROFILE=vla \
PREPARE=1 \
EPISODE_LIMIT=20 \
EPISODE_COUNT=-1 \
TOTAL_CHUNKS=1 \
GPU_IDS=0 \
PORT_BASE=8765 \
ARMS="navie_vla_c03 navie_vla_c04" \
OVERWRITE=0 \
bash "$ROOT/scripts/run_navie_navila_bridge_eval.sh"
```

### Full Command

```bash
ROOT=/home/kj/GSA_family/contribution3
WORK=$ROOT/experiments/navila_navie_wm_full
mkdir -p "$WORK"
ln -sfn "$ROOT/experiments/navila_navie_c00_c04_4gpu/results_navie_vla_c00" \
  "$WORK/results_navie_vla_c00"

ROOT_DIR="$ROOT" \
DATASET_WORK_ROOT="$ROOT/experiments/navie_vlnce" \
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
ARMS="navie_vla_c01 navie_vla_c02 navie_vla_c03 navie_vla_c04" \
OVERWRITE=0 \
bash "$ROOT/scripts/run_navie_navila_bridge_eval.sh"
```

If evaluating the selector, make sure
`R2R_VLNCE_navie_vla_wm_selector/val_unseen/val_unseen.json.gz` exists under
`DATASET_WORK_ROOT`, then append `navie_vla_wm_selector` to `ARMS`.

### Required Output

Report:

```text
summary: experiments/navila_navie_wm_full/navie_vla_summary.txt
logs:    experiments/navila_navie_wm_full/logs/
chunks:  experiments/navila_navie_wm_full/results_<arm>/
```

Main question:

```text
Does the selector match or exceed c04 success while reducing c04 broke=145?
```

## Agent B: Uni-NaVid

### Responsibility

Evaluate the same NavIE arms on Uni-NaVid and test whether the selector avoids
the negative transfer observed from `c04` and `len38`.

Known baseline to keep in mind:

```text
c00 success = 0.5041
c04 success = 0.4774
c04 fixed/broke = 128/166
len38 success = 0.4454
```

### Smoke Command

```bash
ROOT=/home/kj/GSA_family/contribution3
WORK=$ROOT/experiments/uninavid_navie_wm_smoke20
mkdir -p "$WORK"
ln -sfn "$ROOT/experiments/uninavid_navie_smoke20/results_navie_vla_c00" \
  "$WORK/results_navie_vla_c00"

ROOT_DIR="$ROOT" \
DATASET_WORK_ROOT="$ROOT/experiments/navie_vlnce_uninavid_smoke20" \
WORK_ROOT="$WORK" \
SPLIT=val_unseen \
PREFIX=navie_vla \
PROFILE=vla \
PREPARE=1 \
EPISODE_LIMIT=20 \
EPISODE_COUNT=-1 \
TOTAL_CHUNKS=1 \
GPU_IDS=0 \
PORT_BASE=8865 \
ARMS="navie_vla_c03 navie_vla_c04" \
OVERWRITE=0 \
bash "$ROOT/scripts/run_navie_uninavid_bridge_eval.sh"
```

### Full Command

```bash
ROOT=/home/kj/GSA_family/contribution3
WORK=$ROOT/experiments/uninavid_navie_wm_full
mkdir -p "$WORK"
ln -sfn "$ROOT/experiments/uninavid_navie_full_c00_c04_3gpu_independent/results_navie_vla_c00" \
  "$WORK/results_navie_vla_c00"

ROOT_DIR="$ROOT" \
DATASET_WORK_ROOT="$ROOT/experiments/navie_vlnce" \
WORK_ROOT="$WORK" \
SPLIT=val_unseen \
PREFIX=navie_vla \
PROFILE=vla \
PREPARE=0 \
EPISODE_COUNT=-1 \
TOTAL_CHUNKS=3 \
GPU_IDS=0,1,2 \
PORT_BASE=8865 \
ARMS="navie_vla_c01 navie_vla_c02 navie_vla_c03 navie_vla_c04" \
OVERWRITE=0 \
bash "$ROOT/scripts/run_navie_uninavid_bridge_eval.sh"
```

If evaluating the selector, make sure
`R2R_VLNCE_navie_vla_wm_selector/val_unseen/val_unseen.json.gz` exists under
`DATASET_WORK_ROOT`, then append `navie_vla_wm_selector` to `ARMS`.

### Required Output

Report:

```text
summary: experiments/uninavid_navie_wm_full/navie_vla_summary.txt
logs:    experiments/uninavid_navie_wm_full/logs/
chunks:  experiments/uninavid_navie_wm_full/results_<arm>/
```

Main question:

```text
Does the selector avoid the c04/len38 drop and stay at least near c00?
```

## Agent C: Official VLN-CE

### Responsibility

Evaluate the same NavIE arms on the official VLN-CE / R2R-CE baseline. This is
the strongest sanity check that the selector is not merely a NaVILA-specific
prompt hack.

Known baseline to keep in mind:

```text
c00 success = 0.3013
c04 success = 0.2844
c04 fixed/broke = 183/214
```

### Smoke Command

```bash
ROOT=/home/kj/GSA_family/contribution3
WORK=$ROOT/experiments/navie_vlnce_wm_smoke50
mkdir -p "$WORK"
ln -sfn "$ROOT/experiments/navie_vlnce_smoke50/results_navie_vla_c00" \
  "$WORK/results_navie_vla_c00"

ROOT_DIR="$ROOT" \
WORK_ROOT="$WORK" \
SPLIT=val_unseen \
PREFIX=navie_vla \
PROFILE=vla \
PREPARE=1 \
EPISODE_LIMIT=50 \
EPISODE_COUNT=50 \
GPU_IDS="[0]" \
NUM_ENVIRONMENTS=1 \
ARMS="navie_vla_c01 navie_vla_c02 navie_vla_c03 navie_vla_c04" \
OVERWRITE=0 \
bash "$ROOT/scripts/run_navie_vlnce_eval.sh"
```

### Full Command

```bash
ROOT=/home/kj/GSA_family/contribution3
WORK=$ROOT/experiments/navie_vlnce_wm_full
mkdir -p "$WORK"
ln -sfn "$ROOT/experiments/navie_vlnce_full_c00_c04_independent/results_navie_vla_c00" \
  "$WORK/results_navie_vla_c00"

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
ARMS="navie_vla_c01 navie_vla_c02 navie_vla_c03 navie_vla_c04" \
OVERWRITE=0 \
bash "$ROOT/scripts/run_navie_vlnce_eval.sh"
```

If evaluating the selector, prepare the selector dataset under
`WORK_ROOT/R2R_VLNCE_navie_vla_wm_selector`, then append
`navie_vla_wm_selector` to `ARMS`.

### Required Output

Report:

```text
summary: experiments/navie_vlnce_wm_full/navie_vla_vlnce_summary.txt
logs:    experiments/navie_vlnce_wm_full/results_<arm>/eval.log
stats:   experiments/navie_vlnce_wm_full/results_<arm>/stats_ckpt_0_val_unseen.json
```

Main question:

```text
Does the selector avoid c04 negative transfer and preserve c00 performance?
```

## Summary Recompute

If result files already exist, summaries can be recomputed without rerunning
navigation.

NaVILA bridge:

```bash
PY=/home/kj/anaconda3/envs/gsavln/bin/python
ROOT=/home/kj/GSA_family/contribution3
WORK=$ROOT/experiments/navila_navie_wm_full

$PY $ROOT/scripts/navie_vln_family_summary.py \
  --raw "$WORK/results_navie_vla_c00" \
  --raw-name navie_vla_c00 \
  --split val_unseen \
  --total-chunks 4 \
  --mode bridge \
  --metrics success spl ndtw distance_to_goal oracle_success \
  --arm "navie_vla_c01=$WORK/results_navie_vla_c01" \
  --arm "navie_vla_c02=$WORK/results_navie_vla_c02" \
  --arm "navie_vla_c03=$WORK/results_navie_vla_c03" \
  --arm "navie_vla_c04=$WORK/results_navie_vla_c04"
```

Uni-NaVid bridge:

```bash
PY=/home/kj/anaconda3/envs/gsavln/bin/python
ROOT=/home/kj/GSA_family/contribution3
WORK=$ROOT/experiments/uninavid_navie_wm_full

$PY $ROOT/scripts/navie_vln_family_summary.py \
  --raw "$WORK/results_navie_vla_c00" \
  --raw-name navie_vla_c00 \
  --split val_unseen \
  --total-chunks 3 \
  --mode bridge \
  --metrics success spl ndtw distance_to_goal oracle_success \
  --arm "navie_vla_c01=$WORK/results_navie_vla_c01" \
  --arm "navie_vla_c02=$WORK/results_navie_vla_c02" \
  --arm "navie_vla_c03=$WORK/results_navie_vla_c03" \
  --arm "navie_vla_c04=$WORK/results_navie_vla_c04"
```

Official VLN-CE:

```bash
PY=/home/kj/anaconda3/envs/gsavln/bin/python
ROOT=/home/kj/GSA_family/contribution3
WORK=$ROOT/experiments/navie_vlnce_wm_full

$PY $ROOT/scripts/navie_vln_family_summary.py \
  --raw "$WORK/results_navie_vla_c00" \
  --raw-name navie_vla_c00 \
  --split val_unseen \
  --mode official \
  --metrics success spl ndtw distance_to_goal oracle_success \
  --arm "navie_vla_c01=$WORK/results_navie_vla_c01" \
  --arm "navie_vla_c02=$WORK/results_navie_vla_c02" \
  --arm "navie_vla_c03=$WORK/results_navie_vla_c03" \
  --arm "navie_vla_c04=$WORK/results_navie_vla_c04"
```

Append selector arms to these commands when available.

## Final Report Template

Each agent should return the following:

```text
Agent:
Navigator:
Split:
Arms evaluated:
GPU / chunks:
Summary path:
Main table:
  c00:
  c01:
  c02:
  c03:
  c04:
  selector, if run:
Best non-oracle arm:
Fixed/broke vs c00:
Failures or missing files:
Interpretation:
```

The coordinator should combine the three reports into one cross-agent table:

```text
agent        c00 SR    c04 SR    selector SR    c04 fixed/broke    selector fixed/broke
NaVILA
Uni-NaVid
VLN-CE
```

The selector is promising only if it satisfies this pattern:

```text
NaVILA:    selector >= c00 and close to or better than c04, with fewer broke than c04
Uni-NaVid: selector >= c04 and preferably close to c00
VLN-CE:    selector >= c04 and preferably close to c00
```

If the selector only improves NaVILA and still hurts Uni-NaVid or VLN-CE, frame
it as a NaVILA-specific interface optimizer, not a general agent-aware method.
