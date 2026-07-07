# NavIE-v2 — AAAI Manuscript

## Files
- `main.tex` — entry point (AAAI-25 format); `\input`s the 7 section fragments.
- `sections/00_abstract.tex` … `06_conclusion.tex` — the paper body.
- `references.bib` — bibliography.
- `PAPER_SPEC.md` — the shared writing spec for the contribution3 paper. Not part of the build.

## Build
```bash
pdflatex main && bibtex main && pdflatex main && pdflatex main
```
(No LaTeX engine is installed in this environment, so the manuscript was statically checked here rather than compiled.)

## TODO before submission
1. **AAAI style files** — `main.tex` uses `\usepackage{aaai25}` and `\bibliographystyle{aaai25}`. Place the current AAAI author-kit files next to `main.tex`.
2. **AAAI-ready polish** — tighten wording, fit tables to the page budget, and add the final figure.
3. **Figure** — add a real NavIE-v2 pipeline figure: original instruction, deterministic agent-aware enhancement, frozen navigator, paired evaluation.

## Content notes
- This is the contribution3 paper, not the older style-repair manuscript.
- The core claim is evaluated on original dataset instructions. Copied legacy style experiments are reference assets only.
- Current complete headline evidence is NaVILA on full VLN-CE val_unseen. Uni-NaVid and official VLN-CE full validations are complete and negative on SR/SPL/nDTW, so they are written as boundary evidence.
- All current `\cite` keys and `\label`/`\ref` pairs were statically checked.
