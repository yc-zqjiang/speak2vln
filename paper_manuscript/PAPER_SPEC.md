# NavIE-v2 paper spec

## Core Claim

Original human navigation instructions are not always the best input interface
for frozen embodied navigation agents. A deterministic, semantic-preserving,
agent-aware instruction enhancement can improve a frozen agent without changing
model weights, perception, training data, or action policy.

## Method Name

Use **NavIE-v2** throughout.

Main VLA arm:

- `c00`: original instruction, whitespace normalized.
- `c04`: `order_stop`, which adds route-order prefix, lightweight `Then`
  sequencing, and a conditional final stop cue.

## What This Paper Is Not

- It is not the older style-repair paper.
- It is not style robustness or user-style repair.
- It is not a universal rewrite method for all VLN agents.
- It should not use legacy style-repair directories as main evidence; those
  directories are copied reference assets from the older project.

## Evidence To Use

Main completed evidence:

- NaVILA full VLN-CE/R2R-CE `val_unseen`, 1839 paired episodes.
- `c00` SR 0.3736, SPL 0.3367, nDTW 0.5496, D2G 6.2424, OSR 0.4356.
- `c04` SR 0.4383, SPL 0.3944, nDTW 0.5744, D2G 6.1121, OSR 0.5079.
- Delta: +0.0647 SR, +0.0576 SPL, +0.0248 nDTW, -0.1303 D2G, +0.0723 OSR.
- Fixed/broke 264/145; McNemar p=5.388e-09.
- Changed-only SR delta +0.0707 over 1682 changed instructions.

Supporting/boundary evidence:

- VLN-CE official smoke-50 is directional only: `c04` +0.04 SR.
- Uni-NaVid smoke-20 is SR-neutral, OSR positive.
- R2R/GR-DUET full classic candidate pool is negative/boundary evidence.
- IR2R old candidate pool gives supporting evidence that original instructions
  can be improved, but it is not the main VLA result.

Running experiments:

- Full official VLN-CE `c00` vs `c04`:
  `experiments/navie_vlnce_full_c00_c04`.
- Full Uni-NaVid `c00` vs `c04`:
  `experiments/uninavid_navie_full_c00_c04_3gpu`.

## Required Guard

Before reporting any result as contribution3 original-instruction evidence, run:

```bash
python scripts/check_navie_original_data.py
```

The guard must pass.

## Framing

Use this phrasing:

> Agent-aware instruction-side test-time adaptation for frozen embodied
> navigation agents.

Avoid:

- "works for all VLN agents"
- "universal prompt"
- "style normalization"
- "style repair"

## Must-Have Experiments Before Submission

1. NaVILA full ablation: `c00/c01/c02/c03/c04`.
2. Uni-NaVid larger or full original-instruction evaluation.
3. Official VLN-CE full original-instruction evaluation.
4. Faithfulness audit and fixed/broken examples.
5. Generic prompt baselines to address "prompt engineering".
