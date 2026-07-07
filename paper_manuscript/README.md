# SCFE — AAAI manuscript

## Files
- `main.tex` — entry point (AAAI-25 format); `\input`s the 7 section fragments.
- `sections/00_abstract.tex` … `06_conclusion.tex` — the paper body.
- `references.bib` — bibliography.
- `PAPER_SPEC.md` — the shared writing spec used to draft sections (notation, claims, honest framing). Not part of the build.

## Build
```bash
pdflatex main && bibtex main && pdflatex main && pdflatex main
```
(No LaTeX was available in the authoring environment, so this was not compiled here — build on your machine.)

## TODO before submission (3 items)
1. **AAAI style files** — `main.tex` uses `\usepackage{aaai25}` and `\bibliographystyle{aaai25}`. Download `aaai25.sty` / `aaai25.bst` from the AAAI-25 author kit and place them next to `main.tex`. (To preview without them, temporarily switch to `\documentclass{article}` and a standard `\bibliographystyle{plain}`.)
2. **`[VERIFY]` bib entries** — `references.bib` has two placeholders whose exact authors/venue/year you must fill from the official sources: `gsavln` (GSA-VLN / GR-DUET / GSA-R2R) and `memoir` (IR2R benchmark). Do not submit with the placeholder author fields.
3. **Teaser figure** — `sections/01_introduction.tex` has a placeholder `figure` (`\label{fig:teaser}`) with a `TODO(author)` comment. Replace with the real teaser (styled instruction → SCFE rewriter → canonical → frozen navigator).

## Content notes
- Main CERTIN/SCFE numbers come from `/home/kj/GSA_family/experment_doc/FINAL_RESULTS_AAAI.md` and the detailed `*_result.md`; the universal-converger probe comes from `experiments/universal_converger/gsa_vln/reports/gsa_vln_summary.md`. No number was invented.
- All `\cite` keys are defined in `references.bib` (checked).
- Honest framing is in §Discussion: per-user adaptation remains the main deployment mode; the new leave-one-user-out universal-converger probe gives limited pooled cross-user repair but is heterogeneous. Other caveats: synthetic-but-audited style, baseline labeling (official GR-DUET on GSA-R2R; reproduction SR 80.1 vs published 73 on IR2R), and DUET-style as a robustness footnote only (clean navigator/benchmark-agnostic evidence = IR2R cross-benchmark).
- Tables include `tab:gsa_res` (GSA-R2R Residential), `tab:gsa_nonres` (Non-residential), `tab:ir2r` (IR2R 3-arm), `tab:universal_converger` (LOUO/no-memory controlled probe), and `tab:universal_fewshot` (few-shot scaling).
