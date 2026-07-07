# Contribution 3: NavIE-v2

This folder contains the standalone paper direction for **agent-aware instruction enhancement**:

> Improve frozen VLN/VLA navigation agents by rewriting original route instructions into a more agent-friendly interface.

Read the detailed research note:

- [NAVIE_V2_PAPER_NOTE.md](NAVIE_V2_PAPER_NOTE.md)
- [NAVIE_BASELINE_VALIDATION.md](NAVIE_BASELINE_VALIDATION.md)

Key completed result:

- NaVILA full VLN-CE/R2R-CE `val_unseen`, `c00 original` vs `c04 order_stop`
- SR improves from `0.3736` to `0.4383`
- paired fixed/broke = `264/145`
- McNemar `p = 5.388e-09`

Important result files:

- `experiments/navila_navie_c00_c04_4gpu/navie_vla_summary.txt`
- `experiments/navila_navie_c00_c04_4gpu/final_analysis.md`
- `experiments/navie_vlnce/navie_vla_experiment_report.md`

Unified baseline entry point:

```bash
bash scripts/run_navie_all_baselines.sh
```

Data-source guard:

```bash
python scripts/check_navie_original_data.py
```
