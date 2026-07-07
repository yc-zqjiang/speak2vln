# NavIE-v2 Baseline Validation in `contribution3`

This workspace is now self-contained for the NavIE-v2 experiments, except for
large shared datasets and model checkpoints that already live outside
`contribution2`.

## Current Original-Instruction Assets

These are the assets that support the contribution3 claim on original dataset
instructions:

- `experiments/navie_vlnce*`: NavIE-v2 candidates generated from official
  VLN-CE/R2R-CE `instruction_text`.
- `experiments/navila_navie*`: NaVILA bridge results on `navie_vla_*`
  original-derived dataset variants.
- `experiments/uninavid_navie*`: Uni-NaVid bridge smoke results on
  `navie_vla_*` original-derived dataset variants.
- `experiments/navie_r2r`: classic R2R/GR-DUET original R2R validation.
- `experiments/navie`: IR2R original/instruction-list validation.

Use this guard after changing data:

```bash
python scripts/check_navie_original_data.py
```

## Copied Reference Assets

- `scripts/`: full experiment and analysis script set.
- `third_party/`: VLN-CE, NaVILA, NaVid-VLN-CE, Uni-NaVid, and Habitat v0.1.7.
- `official_ckpt/gsa_r2r_grduet_finetuned.pt`: GR-DUET/GSA-VLN checkpoint.
- `gr_duet_src/map_nav_src`: GR-DUET navigation source.
- `gr_duet_src/datasets`: symlink to `/home/kj/GSA-VLN/GR-DUET/datasets`.
- `experiments/vlnce_scfe`, `experiments/navila_scfe_bridge`,
  `experiments/uninavid_scfe`, `experiments/zero_shot_gsavln`, and
  `experiments/baselines`: copied for reference only. These are style/SCFE or
  user-style experiments from the older contribution2 direction and should not
  be reported as contribution3 original-instruction evidence.
- `experiments/ir2r_user`: source/support data for IR2R experiments.
- `experiments/exp3/rewriter_moira_all_s627`: default old SCFE generator used
  by the VLN-CE SCFE baseline scripts.

Large directories intentionally not copied:

- `experiments/universal_converger` (about 144GB).
- Full `experiments/exp3` rewriter sweep (about 21GB); only the default SCFE
  model and lightweight JSON artifacts were copied.

## External Requirements

These paths are still external by design and are not dependencies on
`contribution2`:

- `/home/kj/GSA-VLN/GR-DUET/datasets`
- `/home/kj/datasets/mp3d`
- `/home/kj/datasets/navila/navila-llama3-8b-8f`
- `/home/kj/datasets/uninavid/uninavid-7b-full-224-video-fps-1-grid-2`
- `/home/kj/datasets/uninavid/eva_vit_g.pth`

The existing conda environments are also reused:

- `/home/kj/anaconda3/envs/gsavln`
- `/home/kj/anaconda3/envs/vlnce`
- `/home/kj/anaconda3/envs/magicdrive`

## Unified Entry Point

Use:

```bash
bash scripts/run_navie_all_baselines.sh
```

By default this runs `ACTION=summary`, which only recomputes or prints summaries
from existing outputs. It does not start GPU jobs.

Common modes:

```bash
ACTION=summary bash scripts/run_navie_all_baselines.sh
ACTION=prepare bash scripts/run_navie_all_baselines.sh
ACTION=smoke BASELINES="vlnce navila uninavid r2r" GPU_IDS=0 bash scripts/run_navie_all_baselines.sh
ACTION=full BASELINES="navila" GPU_IDS=0,1,2,3 bash scripts/run_navie_all_baselines.sh
```

`BASELINES` can include:

- `vlnce`: official VLN-CE / R2R-CE baseline.
- `navila`: NaVILA bridge evaluator.
- `uninavid`: Uni-NaVid bridge evaluator.
- `r2r`: classic R2R / GR-DUET evaluator.

## Current Evidence Snapshot

- NaVILA full `val_unseen`: `c00` success `0.3736`, `c04` success `0.4383`;
  fixed/broke `264/145`, McNemar `p=5.388e-09`.
- VLN-CE official smoke-50: `c04` improves success by `+0.04`.
- Uni-NaVid smoke-20: `c04` is SR-neutral and improves oracle success.
- Classic R2R / GR-DUET full: heavy classic rewrites hurt SR; this is a
  boundary condition supporting the agent-aware framing.

For paper claims, do not treat the smoke runs as full evidence. Use them to
prioritize full runs and ablations.
