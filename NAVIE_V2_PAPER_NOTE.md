# NavIE-v2: Agent-Aware Instruction Enhancement for Frozen VLN/VLA Agents

Date: 2026-07-03

This folder isolates the new contribution from `contribution2`: instead of only improving robustness to stylized/user-specific instructions, the new goal is to make an upgraded instruction outperform the original dataset instruction on frozen navigation agents.

## One-Sentence Claim

Navigation agents, especially VLA/LLM-based agents such as NaVILA, are sensitive to the instruction interface; a lightweight, semantic-preserving, agent-aware instruction enhancement can improve navigation success over the original VLN-CE/R2R-CE instructions without changing model weights, training data, perception, or action policy.

## Why This Is Stronger Than the Previous Style-Robustness Story

The earlier style direction mainly showed that stylized instructions hurt VLN and that a rewriter can recover performance. That is useful, but it can be framed as robustness repair.

This new direction is more persuasive because the baseline is the official/original instruction itself. The positive result says:

- original human navigation instructions are not necessarily optimal inputs for current embodied VLA agents;
- an instruction-side interface can be optimized at test time;
- the gain is obtained with a frozen agent and paired evaluation;
- the effect is large on NaVILA full `val_unseen`.

The recommended paper framing is not "style normalization", but:

**Instruction-side test-time adaptation for frozen embodied navigation agents.**

## Method: NavIE-v2 VLA Profile

Implemented in:

- `scripts/navie_generate_candidates.py`
- `scripts/vlnce_prepare_dataset.py`
- `scripts/navie_vln_family_summary.py`
- `scripts/run_navie_vlnce_prepare.sh`
- `scripts/run_navie_vlnce_eval.sh`
- `scripts/run_navie_navila_bridge_eval.sh`
- `scripts/run_navie_uninavid_bridge_eval.sh`

The VLA profile is selected with:

```bash
--profile vla
```

Candidate arms:

| arm | label | description |
| --- | --- | --- |
| `c00` | original | original dataset instruction, only whitespace cleanup |
| `c01` | goal_stop | append `At the end, stop at the destination.` only when the source lacks stop/wait/stand cues |
| `c02` | then_sequence | preserve original words and add lightweight `Then ...` sequencing |
| `c03` | follow_order | prefix `Follow the route in order.` |
| `c04` | order_stop | combine route-order prefix, lightweight sequencing, and final stop cue when needed |

Faithfulness audit:

- preserve protected direction / landmark / ordinal words;
- reject duplicate candidates;
- reject overly long/short candidates;
- reject low content-overlap candidates;
- failed candidates fall back to original text.

Full VLN-CE `val_unseen` generated data is in:

- `experiments/navie_vlnce/R2R_VLNCE_navie_vla_c00`
- `experiments/navie_vlnce/R2R_VLNCE_navie_vla_c01`
- `experiments/navie_vlnce/R2R_VLNCE_navie_vla_c02`
- `experiments/navie_vlnce/R2R_VLNCE_navie_vla_c03`
- `experiments/navie_vlnce/R2R_VLNCE_navie_vla_c04`

Full-set changed ratios:

| arm | changed |
| --- | ---: |
| `c00` | 3 / 1839 |
| `c01` | 269 / 1839 |
| `c02` | 1640 / 1839 |
| `c03` | 1839 / 1839 |
| `c04` | 1682 / 1839 |

## Completed Experiments

### 1. NaVILA Full Validation: c00 Original vs c04 Order-Stop

Path:

- `experiments/navila_navie_c00_c04_4gpu/navie_vla_summary.txt`
- `experiments/navila_navie_c00_c04_4gpu/final_analysis.md`

Setup:

- model: NaVILA bridge evaluator;
- dataset: VLN-CE/R2R-CE `val_unseen`;
- paired episodes: 1839;
- GPUs: 4;
- comparison: `navie_vla_c00` vs `navie_vla_c04`.

Main result:

| arm | episodes | SR | SPL | nDTW | D2G | OSR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `c00` original | 1839 | 0.3736 | 0.3367 | 0.5496 | 6.2424 | 0.4356 |
| `c04` order_stop | 1839 | 0.4383 | 0.3944 | 0.5744 | 6.1121 | 0.5079 |
| delta | 1839 | +0.0647 | +0.0576 | +0.0248 | -0.1303 | +0.0723 |

Paired success:

| fixed | broke | net | McNemar p |
| ---: | ---: | ---: | ---: |
| 264 | 145 | +119 | 5.388e-09 |

Interpretation:

- This is the current strongest evidence for the new paper.
- The gain is statistically very strong and consistent across chunks.
- Relative SR improvement is about 17.3%.
- The gain comes entirely from actually changed instructions.

Changed-only analysis:

| group | n | raw SR | c04 SR | delta | fixed | broke |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 1839 | 0.3736 | 0.4383 | +0.0647 | 264 | 145 |
| changed only | 1682 | 0.3769 | 0.4477 | +0.0707 | 264 | 145 |
| unchanged fallback | 157 | 0.3376 | 0.3376 | +0.0000 | 0 | 0 |

Per-chunk consistency:

| chunk | n | raw SR | c04 SR | delta | fixed | broke |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 460 | 0.3804 | 0.4478 | +0.0674 | 70 | 39 |
| 1 | 460 | 0.3957 | 0.4826 | +0.0870 | 71 | 31 |
| 2 | 460 | 0.3826 | 0.4348 | +0.0522 | 67 | 43 |
| 3 | 459 | 0.3355 | 0.3878 | +0.0523 | 56 | 32 |

### 2. NaVILA 20-Episode Smoke

Path:

- `experiments/navila_navie_smoke20/navie_vla_summary.txt`

Result:

| arm | SR | SPL | nDTW | D2G | OSR | delta SR | fixed | broke |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `c00` original | 0.7000 | 0.6803 | 0.7312 | 3.5423 | 0.7500 | - | - | - |
| `c03` follow_order | 0.5500 | 0.5313 | 0.6724 | 3.3798 | 0.5500 | -0.1500 | 0 | 3 |
| `c04` order_stop | 0.7500 | 0.6727 | 0.7229 | 2.5581 | 0.7500 | +0.0500 | 2 | 1 |

Interpretation:

- The smoke correctly predicted that `c04` is the safest NaVILA candidate.
- `c03` alone is harmful on NaVILA; the stop/sequence component is important.

### 3. Official VLN-CE Baseline 50-Episode Paired Smoke

Path:

- `experiments/navie_vlnce_smoke50/navie_vla_vlnce_summary.txt`

Result:

| arm | SR | SPL | nDTW | D2G | OSR | delta SR | fixed | broke |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `c00` original | 0.3200 | 0.3000 | 0.5663 | 7.0599 | 0.3600 | - | - | - |
| `c01` goal_stop | 0.3000 | 0.2831 | 0.5537 | 7.3117 | 0.3400 | -0.0200 | 0 | 1 |
| `c02` then_sequence | 0.3400 | 0.3133 | 0.5741 | 6.6852 | 0.3800 | +0.0200 | 2 | 1 |
| `c03` follow_order | 0.3600 | 0.3250 | 0.5542 | 6.5295 | 0.4200 | +0.0400 | 4 | 2 |
| `c04` order_stop | 0.3600 | 0.3251 | 0.5552 | 6.5407 | 0.4200 | +0.0400 | 4 | 2 |

Interpretation:

- Directional positive signal, but only a smoke test.
- Needs full official VLN-CE validation before being used as a central claim.

### 4. Uni-NaVid 20-Episode Smoke

Path:

- `experiments/uninavid_navie_smoke20/navie_vla_summary.txt`

Result:

| arm | SR | SPL | nDTW | D2G | OSR | delta SR | fixed | broke |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `c00` original | 0.7000 | 0.6520 | 0.7827 | 2.4578 | 0.7500 | - | - | - |
| `c03` follow_order | 0.7000 | 0.6622 | 0.7585 | 2.8787 | 0.7500 | +0.0000 | 1 | 1 |
| `c04` order_stop | 0.7000 | 0.6414 | 0.7573 | 2.7571 | 0.8000 | +0.0000 | 1 | 1 |

Interpretation:

- SR-neutral on 20 episodes.
- `c04` improves oracle success but hurts nDTW/SPL slightly.
- Needs larger evaluation before claiming cross-agent generalization.

### 5. IR2R Full Experiment

Path:

- `experiments/navie/navie_full_summary.md`

Key result:

| arm | SR | SPL | nDTW | comment |
| --- | ---: | ---: | ---: | --- |
| original | 79.74 | 75.48 | 80.69 | baseline |
| `c03` sequenced | 80.89 | 76.16 | 80.81 | +1.15 SR, McNemar p=0.04045 |
| entropy selector | 80.84 | 76.58 | 81.53 | +1.11 SR, p=0.0595 |
| oracle upper | 88.51 | - | - | candidate pool has large potential |

Interpretation:

- The older deterministic candidate pool already showed the "better than original" possibility on IR2R.
- Useful as supporting evidence, but not the main result because the new VLA-specific c04 result is cleaner.

### 6. Official R2R / DUET Full Experiment

Path:

- `experiments/navie_r2r/navie_r2r_full_summary.md`

Key result:

| arm | SR | delta SR | comment |
| --- | ---: | ---: | --- |
| original | 65.77 | - | baseline |
| `c01` step_raw | 63.86 | -1.92 | harmful |
| `c02` step_action_norm | 63.47 | -2.30 | harmful |
| `c03` sequenced | 63.94 | -1.83 | harmful |
| `c04` compact_action_norm | 65.26 | -0.51 | near neutral |
| entropy selector | 64.92 | -0.85 | SR lower, SPL/nDTW higher |
| oracle upper | 74.80 | +9.03 | candidate pool has potential |

Interpretation:

- Heavy step-format rewrites can hurt classic BERT/DUET-style VLN encoders.
- This is an important boundary condition, not a failure of the new VLA story.
- The paper should claim "agent-aware instruction enhancement", not universal rewrite for all VLN models.

## Comparison to Previous Style-Robustness Direction

Copied summaries:

- `experiments/vlnce_scfe/summary.txt`
- `experiments/navila_scfe_bridge/summary.txt`
- `experiments/uninavid_scfe/summary.txt`

High-level comparison:

- Style SCFE direction mainly recovers from OOD style perturbation.
- NaVILA SCFE smoke/full available in `contribution2` showed that style restoration can even hurt NaVILA in some settings.
- NavIE-v2 c04 directly beats original instructions on full NaVILA `val_unseen`.

This makes NavIE-v2 a stronger standalone paper candidate.

## Recommended Paper Positioning

Possible titles:

1. **Better Instructions for Frozen Navigation Agents**
2. **Instruction-Side Test-Time Adaptation for Vision-Language Navigation**
3. **Agent-Aware Instruction Enhancement for Vision-Language-Action Navigation**
4. **Original Instructions Are Not Always Optimal: Test-Time Instruction Enhancement for VLN**

Recommended central claim:

> Frozen embodied navigation agents can be improved by a semantic-preserving, agent-aware instruction interface that exposes route order and stopping intent more explicitly.

Do not overclaim:

- Do not say this works for all VLN models.
- Do not say the method is universally beneficial without selection.
- Do not hide the R2R/DUET negative result; use it to motivate agent-aware designs.

## Needed Experiments Before Paper Submission

### Must-Have

1. **NaVILA full ablation**
   - Run `c00/c01/c02/c03/c04` full or at least large fixed subset.
   - Purpose: prove that c04 is not a lucky single prompt.
   - Most important comparisons:
     - `c00` vs `c01`: stop cue only.
     - `c00` vs `c02`: sequencing only.
     - `c00` vs `c03`: order prefix only.
     - `c00` vs `c04`: combined method.

2. **Uni-NaVid larger evaluation**
   - At minimum: fixed 200-500 episodes for `c00` vs `c04`.
   - Better: full `val_unseen` if runtime permits.
   - Purpose: show generalization beyond one VLA agent.

3. **Official VLN-CE full or large evaluation**
   - Run `c00` vs `c04`; optionally add `c02/c03`.
   - Purpose: show whether the method also helps non-NaVILA continuous VLN baselines.

4. **Statistical reporting**
   - Paired McNemar for SR.
   - Bootstrap CI for SR/SPL/nDTW deltas.
   - Per-chunk consistency table.

5. **Faithfulness / semantic preservation audit**
   - Report protected-token preservation rates.
   - Report changed ratios.
   - Include examples of fixed and broke episodes.
   - Optional: human audit on 100 random rewrites.

### Strongly Recommended

6. **Selective application**
   - Current NaVILA result has 264 fixed but 145 broke.
   - A selector that avoids some broke cases could push SR higher.
   - Possible signals:
     - text-only rewrite risk score;
     - instruction length / number of clauses;
     - whether source already has clear stop cue;
     - model action entropy or rollout uncertainty if available;
     - LLM self-check for whether c04 over-segments the instruction.

7. **Alternative prompt baselines**
   - Add simple prompt-only baselines:
     - `Follow this instruction carefully: ...`
     - `Navigate step by step: ...`
     - `Stop when you reach the destination: ...`
   - Purpose: show NavIE-v2 is not just a generic prompt prefix.

8. **Cross-model boundary study**
   - Include classic R2R/DUET result as negative/boundary evidence.
   - Claim: instruction enhancement must match the agent interface.

9. **Runtime / cost analysis**
   - NavIE-v2 generation is deterministic and offline.
   - At inference time, the only cost is longer instruction text.
   - For NaVILA, c04 also reduced average steps taken in the full result, which is a useful efficiency angle.

### Optional

10. **LLM-generated variants**
    - Generate semantically equivalent agent-aware rewrites using an LLM.
    - Compare against deterministic c04.
    - Risk: faithfulness and cost become harder to control.

11. **Human navigation readability**
    - Show c04 remains readable and not adversarial to humans.
    - Useful if reviewers call it "prompt engineering".

## Reproduction Commands

Prepare full VLN-CE variants:

```bash
PREFIX=navie_vla PROFILE=vla NUM_ENHANCED=4 bash scripts/run_navie_vlnce_prepare.sh
```

NaVILA full `c00` vs `c04`:

```bash
CKPT_PATH=/home/kj/datasets/navila/navila-llama3-8b-8f \
DATASET_WORK_ROOT=/home/kj/GSA_family/contribution3/experiments/navie_vlnce \
WORK_ROOT=/home/kj/GSA_family/contribution3/experiments/navila_navie_c00_c04_4gpu \
PREPARE=0 EPISODE_COUNT=-1 TOTAL_CHUNKS=4 GPU_IDS=0,1,2,3 \
ARMS='navie_vla_c00 navie_vla_c04' OVERWRITE=1 \
  bash scripts/run_navie_navila_bridge_eval.sh
```

VLN-CE fixed smoke:

```bash
WORK_ROOT=experiments/navie_vlnce_smoke50 EPISODE_LIMIT=50 EPISODE_COUNT=-1 OVERWRITE=1 \
ARMS='navie_vla_c00 navie_vla_c01 navie_vla_c02 navie_vla_c03 navie_vla_c04' \
  bash scripts/run_navie_vlnce_eval.sh
```

Uni-NaVid smoke:

```bash
DATASET_WORK_ROOT=experiments/navie_vlnce_uninavid_smoke20 \
WORK_ROOT=experiments/uninavid_navie_smoke20 \
EPISODE_LIMIT=20 EPISODE_COUNT=-1 TOTAL_CHUNKS=1 GPU_IDS=0 \
ARMS='navie_vla_c00 navie_vla_c03 navie_vla_c04' OVERWRITE=1 \
  bash scripts/run_navie_uninavid_bridge_eval.sh
```

## Folder Inventory

Important files in this contribution:

```text
scripts/
  navie_generate_candidates.py
  navie_select_candidates.py
  navie_vln_family_summary.py
  vlnce_prepare_dataset.py
  run_navie_vlnce_prepare.sh
  run_navie_vlnce_eval.sh
  run_navie_navila_bridge_eval.sh
  run_navie_uninavid_bridge_eval.sh
  run_navie_ir2r_experiment.sh
  run_navie_r2r_experiment.sh

experiments/navie_vlnce/
  full VLN-CE NavIE-v2 text maps and generated datasets
  navie_vla_experiment_report.md

experiments/navila_navie_c00_c04_4gpu/
  full NaVILA c00-vs-c04 result
  navie_vla_summary.txt
  final_analysis.md

experiments/navie_vlnce_smoke50/
  paired official VLN-CE 50-episode smoke

experiments/navila_navie_smoke20/
  paired NaVILA 20-episode smoke

experiments/uninavid_navie_smoke20/
  paired Uni-NaVid 20-episode smoke

experiments/navie/
  prior IR2R full summary

experiments/navie_r2r/
  prior official R2R/DUET full summary
```

## Current Bottom Line

This is a credible standalone paper direction.

The strongest completed claim is:

> On full NaVILA VLN-CE/R2R-CE `val_unseen`, NavIE-v2 c04 improves frozen-agent success from 37.36% to 43.83%, with +6.47 absolute SR, +5.76 SPL, +2.48 nDTW, +7.23 OSR, and a highly significant paired McNemar test.

The next step is to strengthen generality and mechanism with ablations and at least one more VLA method.
