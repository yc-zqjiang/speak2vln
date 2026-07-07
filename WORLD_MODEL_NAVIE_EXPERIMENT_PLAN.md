# World-Model NavIE Experiment Plan

## Goal

Design and validate an advanced NavIE variant that uses a learned world model to
score whether a candidate instruction is grounded in a plausible future route.
The method should support ten-shot user adaptation, but the world-model verifier
must be useful even before full user-personalization is finished.

Core claim to test:

> A frozen navigation agent can benefit from instruction adaptation when the
> candidate instruction is selected by target-agent and world-grounded evidence,
> rather than by a universal text rule.

The current `len38` gate is NaVILA-specific and does not transfer to official
VLN-CE or Uni-NaVid. This experiment replaces that hand rule with a learned
world-model consistency score.

## High-Level Method

For each episode and candidate instruction:

```text
original instruction x
        |
NavIE candidate pool {c00, c01, c02, c03, c04, optional user-conditioned candidates}
        |
World Model Verifier
        |
candidate consistency scores
        |
Agent-aware selector
        |
chosen instruction for frozen navigation agent
```

The world model predicts either:

1. a future observation embedding sequence, or
2. a subgoal embedding sequence,

conditioned on the candidate instruction and the current visual context. A
candidate receives a high score when its predicted future/subgoals are consistent
with the route evidence available at test time.

Important constraint:

**Do not use test success labels or oracle success labels for candidate
selection.** Reference paths may be used to train the world model on training
splits, but not to select candidates on `val_unseen`.

## Data

### Primary Environment

Use VLN-CE/R2R-CE because it already has:

- official `instruction_text`;
- simulator access;
- reference path / ground-truth metrics for evaluation;
- existing NavIE candidate datasets in:

```text
experiments/navie_vlnce/
```

### Splits

Use this protocol:

```text
World-model training: VLN-CE train
World-model validation / hyperparameter selection: VLN-CE val_seen
Final navigation evaluation: VLN-CE val_unseen
```

If train extraction is too expensive, start with:

```text
train: val_seen
dev: held-out 20% of val_seen
test: val_unseen
```

but label it as a prototype, not the final experiment.

### Candidate Arms

Start with existing NavIE VLA candidates:

```text
c00 = original
c01 = goal_stop
c02 = then_sequence
c03 = follow_order
c04 = order_stop
```

Later add user-conditioned candidates:

```text
c05 = user_style_canonicalized
c06 = user_style_plus_world_subgoals
```

Do not tune on `val_unseen`.

## World Model Variant A: Future Observation Embedding Predictor

### Training Target

For each training episode, replay or sample the reference path and extract
visual embeddings at `K` future anchors:

```text
y_1, y_2, ..., y_K
```

Recommended first setting:

```text
K = 4
visual encoder = DINOv2 or CLIP image encoder
anchor positions = 25%, 50%, 75%, 100% along the reference path
```

The final anchor should represent the destination / stopping region.

### Input

For a candidate instruction `c`:

```text
text embedding:        E_text(c)
initial observation:   E_img(o_0)
optional user profile: z_u
```

User profile `z_u` is absent in the first world-model-only experiment.

### Model

Prototype architecture:

```text
Text encoder: pretrained T5/MPNet/CLIP text encoder
Visual context encoder: frozen CLIP/DINO image encoder
Fusion: small Transformer or MLP
Decoder: K learned query tokens -> predicted future embeddings
```

Output:

```text
\hat{y}_1, \hat{y}_2, ..., \hat{y}_K
```

### Loss

Use a combination:

```text
L = L_cosine + L_InfoNCE + L_order
```

Where:

- `L_cosine`: cosine distance between predicted and reference future embeddings;
- `L_InfoNCE`: contrastive loss against future embeddings from other episodes;
- `L_order`: encourages anchor 1/2/3/4 to match the correct temporal order.

Start simple:

```text
L = mean_k (1 - cosine(\hat{y}_k, y_k)) + InfoNCE
```

## World Model Variant B: Subgoal Sequence Predictor

This is the more interpretable version.

### Target Construction

Convert each reference path into a compact subgoal sequence:

```text
subgoal_1, subgoal_2, ..., subgoal_K
```

Each subgoal can be represented as:

```text
[relative direction, progress bin, visual embedding, optional landmark tokens]
```

Example:

```text
subgoal_1: move through doorway / hallway-like visual embedding
subgoal_2: turn near couch-like visual embedding
subgoal_3: approach rug-like visual embedding
subgoal_4: stop at destination
```

Do not require perfect semantic labels at first. The visual embedding sequence is
enough for a first version.

### Loss

Use:

```text
embedding prediction loss
stop-location loss
temporal order loss
```

If landmark labels are available or can be weakly extracted, add:

```text
landmark consistency loss
```

## Test-Time Candidate Scoring

There are two allowed scoring modes.

### Mode 1: No-Rollout World Consistency

Use the learned world model only:

```text
S_world(c) = confidence / likelihood of predicted future sequence
```

Possible signals:

- prediction entropy;
- embedding norm / confidence head;
- agreement among dropout or ensemble predictions;
- plausibility score from a discriminator trained to distinguish correct
  instruction-path pairs from mismatched pairs.

This mode is cheap but weaker.

### Mode 2: Short-Rollout Consistency

For each candidate `c`, run the frozen agent for a short horizon `H` without
using success labels:

```text
H = 5 to 10 agent decisions
```

Collect observed image embeddings:

```text
r_1, r_2, ..., r_H
```

Compare them to the world model predicted sequence:

```text
\hat{y}_1, ..., \hat{y}_K
```

Use soft-DTW or max-alignment cosine:

```text
S_align(c) = DTW_cosine(\hat{y}_{1:K}, r_{1:H})
```

Also add behavior-risk features:

```text
early_stop
rotation_loop
low_progress
high_action_repetition
```

Final score:

```text
S(c) =
  alpha * S_align(c)
+ beta  * S_world(c)
+ gamma * S_agent_conf(c)
- lambda * rewrite_risk(c)
```

The selected candidate is:

```text
c* = argmax_c S(c)
```

with a conservative fallback:

```text
if S(c*) - S(c00) < margin:
    choose c00
```

Recommended first implementation:

```text
candidate pool = {c00, c01, c02, c03, c04}
H = 5
K = 4
fallback margin tuned on val_seen only
```

## Ten-Shot User Adaptation

The ten-shot user module should be added after the world-model verifier works.

### User Calibration Input

Each user provides:

```text
10 navigation utterances
```

For simulated users, use GSA-R2R / IR2R persona-style instructions:

```text
calibration: 10 utterances per user
test: remaining utterances from same user
```

For original VLN-CE, simulate user style by paraphrasing official instructions
with controlled style transformations, but keep a clean audit trail.

### User Profile

Compute:

```text
z_u = [symbolic style stats ; neural text embedding]
```

Symbolic stats:

- mean word count;
- stop-cue rate;
- sequencing-word rate;
- direction-word density;
- landmark-word density;
- clause count;
- ambiguity-word rate: near, around, by, past, toward;
- imperative-verb density.

Neural component:

```text
mean pooled sentence embedding over 10 utterances
```

### User-Conditioned Candidate Generation

The candidate generator may use `z_u` to decide which fields to make explicit.

Examples:

```text
if user often omits stop cues:
    prefer stop-enhanced candidates

if user uses long multi-clause sentences:
    prefer subgoal segmentation

if user uses landmarks densely:
    preserve landmarks and avoid action normalization
```

The world model then verifies whether those user-conditioned candidates remain
grounded.

## Experimental Matrix

### Stage 0: Sanity Checks

Run before training:

```text
1. Verify candidate text maps have 1839 val_unseen entries.
2. Verify c00 is only whitespace-normalized official text.
3. Verify no test success labels are read by the selector.
4. Verify any reference-path features used for scoring come only from train/val_seen, not val_unseen selection.
```

### Stage 1: World Model Quality

Report on train/val_seen:

```text
future embedding retrieval Recall@1/5/10
mean cosine similarity
temporal order accuracy
destination embedding Recall@K
```

Baselines:

```text
random future embeddings
text-only average route embedding
initial-observation-only predictor
instruction + initial observation predictor
```

### Stage 2: Candidate Selection Offline, No Navigation

For each episode on `val_seen`:

```text
score c00-c04 using the world model
select c*
```

Evaluate whether the selector tends to avoid known harmful candidates on
`val_seen`. This is diagnostic only.

Do not tune on `val_unseen`.

### Stage 3: Frozen Agent Evaluation

Run selected instructions on:

```text
NaVILA
Official VLN-CE baseline
Uni-NaVid
R2R/GR-DUET if dataset conversion is available
```

Primary metrics:

```text
SR
SPL
nDTW
D2G
OSR
fixed/broke vs c00
McNemar p
```

Compare:

```text
c00 original
c04 order_stop
len38 gate
world-model selector, no rollout
world-model selector, short rollout
10-shot user style only
10-shot + world-model selector
```

### Stage 4: User Ten-Shot Evaluation

For each user/persona:

```text
sample 10 calibration utterances
build z_u
select/generate candidate instructions for remaining test episodes
evaluate frozen agent
```

Repeat across multiple random calibration samples:

```text
seeds = 3 or 5
```

Report:

```text
mean +/- std SR
fixed/broke
style profile stability
```

## Expected Outcomes

The strongest positive result would be:

```text
world-model selector > c04 > c00 on NaVILA
world-model selector avoids c04 harm on official VLN-CE / Uni-NaVid
10-shot user profile improves over non-personalized selector
```

Acceptable result:

```text
NaVILA improves strongly;
other agents show that different interfaces are preferred;
per-agent calibration reduces harm relative to universal c04 / len38.
```

Bad result:

```text
world-model selector cannot beat c00 and cannot reduce broke.
```

If this happens, analyze whether the failure is from:

- poor future-embedding prediction;
- poor candidate diversity;
- short-rollout noise;
- agent non-determinism;
- mismatch between visual embedding space and navigation-relevant subgoals.

## Anti-Leakage Rules

These are mandatory.

1. Do not use `val_unseen` success labels to choose thresholds, model weights, or
   candidate rules.
2. Do not use `val_unseen` reference path embeddings for candidate selection.
3. If `val_unseen` reference path embeddings are used for analysis, label them
   as oracle diagnostics only.
4. Tune `alpha/beta/gamma/lambda/margin` only on train/val_seen or a dedicated
   calibration split.
5. For ten-shot user adaptation, do not use the user's test episodes in the
   profile.

## Implementation Tasks For Agents

### Agent A: Data Extraction

Deliver:

```text
scripts/extract_world_model_targets.py
experiments/world_model/targets_train.jsonl
experiments/world_model/targets_val_seen.jsonl
```

Each JSONL row:

```json
{
  "episode_id": "...",
  "split": "train",
  "instruction": "...",
  "initial_obs_embedding": [...],
  "future_obs_embeddings": [[...], [...], [...], [...]],
  "scene_id": "...",
  "path_length": 12.3
}
```

### Agent B: World Model Training

Deliver:

```text
scripts/train_world_model_verifier.py
experiments/world_model/checkpoints/best.pt
experiments/world_model/val_seen_metrics.json
```

Start with a small model. Do not overbuild before confirming retrieval metrics.

### Agent C: Candidate Scoring

Deliver:

```text
scripts/score_navie_candidates_world_model.py
experiments/world_model_scores/val_seen_scores.jsonl
experiments/world_model_scores/val_unseen_scores.jsonl
```

Each score row:

```json
{
  "episode_id": "...",
  "candidate": "navie_vla_c04",
  "world_score": 0.72,
  "risk_score": 0.15,
  "selected": false
}
```

### Agent D: Dataset Assembly And Evaluation

Deliver:

```text
experiments/navie_vlnce/navie_vla_world_model_selector.json
experiments/navie_vlnce/R2R_VLNCE_navie_vla_world_model_selector/
experiments/*/results_navie_vla_world_model_selector/
```

Run on at least:

```text
NaVILA full val_unseen
Official VLN-CE full val_unseen
Uni-NaVid full val_unseen
```

### Agent E: Analysis

Deliver:

```text
experiments/world_model_selector_summary.md
```

Include:

- aggregate metrics;
- fixed/broke;
- per-candidate selection distribution;
- examples where world model avoids harm;
- examples where world model causes harm;
- ablation table.

## Minimum Viable Prototype

If time is limited, do this first:

1. Train future-observation embedding predictor on `val_seen`.
2. Score only `{c00, c04}`.
3. Select candidate using world score plus conservative fallback.
4. Evaluate on NaVILA full.
5. If positive, extend to official VLN-CE and Uni-NaVid.

This MVP is enough to test whether the world-model idea has signal before
building ten-shot personalization.

## Paper Framing If Successful

Proposed method name:

```text
NavIE-WM: World-Verified Personalized Instruction Enhancement
```

Potential contribution statement:

> We introduce a world-verified instruction adaptation framework that learns a
> user's navigation-language interface from only ten utterances and selects
> rewritten instructions by predicting whether their implied future subgoals are
> visually and temporally plausible for the target agent.

