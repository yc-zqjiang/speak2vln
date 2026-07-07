# SCFE paper — shared spec (ALL section writers MUST follow for consistency)

## Method name & one-liner
- **SCFE** = **Style-Canonicalizing Front-End**. Always call it SCFE.
- One-liner: a lightweight (flan-T5-base) **style-canonicalizing front-end** that rewrites a user-style navigation instruction back into **canonical R2R style**, then feeds it to a **frozen** VLN navigator. **Zero navigator gradient**, **per-user adaptation**, label-free OOD gate.

## The story (narrative arc — keep consistent)
1. Real robots are **persistently deployed** to a scene and a **specific user** whose instruction *style* is stable (ornate / technical / colloquial). VLN navigators are trained on canonical R2R style → user-style instructions are **out-of-distribution (OOD)** and hurt success.
2. The persistent-memory navigator (GR-DUET) stores scene geometry/visual graph but has **no text channel** → user style is **orthogonal / structurally non-redundant** with its memory. So the right place to intervene is the **input (instruction) text**, not the frozen navigator.
3. SCFE = canonicalize the styled instruction back in-distribution before the frozen navigator. Train it **per-user** (the deployed user's own style); a **label-free OOD gate** (the rewriter's own edit magnitude) skips already-canonical users.
4. Validated on **GSA-R2R (both regions)** on the **official released GR-DUET** baseline, and **zero-shot cross-benchmark on IR2R** (the cross-benchmark transfer is the clean navigator/benchmark-agnostic evidence).

## Key claims (supported by results — do NOT overclaim beyond these)
- On style-OOD users (moira/ornate, sheldon/technical), SCFE recovers large SR: GSA-R2R Residential moira +7.83, sheldon +5.28 (significant), **reaching the LLM-oracle ceiling** (moira 109%).
- Gain is **monotone in how style-OOD the user is** (a mechanism signature, not a blanket effect).
- Holds in **both GSA-R2R regions** (Non-res moira +7.61, keith +3.44 significant).
- **Cross-benchmark zero-shot to IR2R**: styling costs -6.51 SR, SCFE recovers +6.85 to full parity (p<1e-14).
- **Per-user data suffices** (MODE=self pooled +4.00 >= MODE=all +3.23): no multi-user corpus needed.
- **Label-free OOD gate** makes SCFE harmless to in-distribution users.
- **Zero navigator gradient** throughout.

## Honest framing (MUST include, do not hide)
- GSA-R2R baseline = **official released GR-DUET** (citable). IR2R baseline = **our GR-DUET reproduction (CLIP-ViT-B/16), val\_unseen SR 80.1**; report published GR-DUET 73 alongside and attribute the gap to stronger features/augmentation. The SCFE effect is a **within-navigator paired delta** (valid regardless of absolute baseline strength).
- Style is **synthetic** (GSA-R2R User split personas; IR2R styled by LLM role-play), audited for navigation-token faithfulness (0 real route errors).
- Positioning is **per-user adaptation** (NOT zero-shot generalization to unseen users; leave-one-user-out fails — and that is consistent with the persistent-deployment task).
- **DUET-style (memory-ablated) baseline is a robustness FOOTNOTE only**: SCFE there is mixed/weak (pooled +1.54; sheldon +6.78 significant but moira fails), because evaluating memory-trained weights without memory is noisy. The **clean** navigator/benchmark-agnostic evidence is the IR2R cross-benchmark result, not DUET-style.

## Notation (use consistently)
- SR = success rate (%); SPL, nDTW standard. t-SR = tour-level success (IR2R iterative). $\Delta$SR = SR(rewrite) - SR(raw), the headline metric. Report McNemar $p$ for paired significance.
- Users: child, keith, moira, rachel, sheldon (5 GSA-R2R User-split personas; moira=ornate, sheldon=technical, rachel=already-canonical).

## Citation keys (use ONLY these; do not invent)
anderson2018r2r, chang2017matterport3d, fried2018speaker, tan2019envdrop, hao2020prevalent, hong2021vlnbert, chen2021hamt, chen2022duet, krantz2023ivln (IR2R/IVLN), wang2023scalevln, raffel2020t5, chung2022flant5 (flan-T5), radford2021clip, devlin2019bert, gsavln (GSA-VLN/GR-DUET/GSA-R2R), memoir (IR2R benchmark numbers), jin2022styletransfer.

## Numbers source
ALL numbers come from `/home/kj/GSA_family/experment_doc/FINAL_RESULTS_AAAI.md` (and the detailed `*_result.md`). Use those exact numbers. Do NOT fabricate any number not in those docs.

## LaTeX conventions
- Output a single `.tex` fragment (no preamble, no \begin{document}). Use `\section{...}`/`\subsection{...}`.
- Tables: `booktabs` (\toprule/\midrule/\bottomrule), `\caption`, `\label{tab:...}`. Reference with `\ref`/`\autoref`.
- Keep it AAAI-length-conscious (concise, no filler). Use `\cite{key}`.

---

# v2 UPGRADE (2026-06-29) — NEW results to integrate (rebut the mock-review's 3 fatal attacks)

Numbers source for ALL v2 results: `experment_doc/AAAI_upgrade_plan.md` (verified runs). Use EXACT numbers below.
New citation key allowed: `qwen25vl` (Qwen2.5-VL-7B-Instruct, the cross-generator / on-robot LLM). Also `bai2023qwen` if a Qwen-family cite is needed.

## NEW EXP A — Cross-generator transfer (rebuts "synthetic / invertible by construction; you undo your own LLM transform")
The IR2R cross-benchmark transfer is now ALSO cross-GENERATOR. We re-style IR2R val_unseen into the moira persona with a DIFFERENT model family (**Qwen2.5-VL-7B**, anchored only by benchmark-provided exemplars, NOT Claude), then apply the FROZEN GSA-R2R-trained moira rewriter zero-shot. Results (frozen GR-DUET reproduction, 2349 ep):
- standard 79.74, **styled-Qwen 76.63 (−3.11 SR, p=7e-5)**, **scfe-Qwen 79.01**: recovery scfe−styled **+2.38 (p=1.6e-3, 77%)**, scfe−standard **−0.72 (p=0.29, n.s.) = parity**.
- The two stylings (Claude-train vs Qwen-test) share only **word-Jaccard 0.41 / 94.8% of sentences ≤0.6 / 22.8% novel tokens** → the rewriter recovers a surface it never trained on, so recovery is NOT inverting its own generator.
- HONEST footnote: Qwen styling is milder than Claude's (−3.11 vs −6.51). An aggressively-ornate setting raised headroom to −9.88 but a faithfulness audit found 37.4% direction-token substitutions (e.g. left→"portward", turn-around→"rotate") that corrupt the route, so we report the faithful milder setting (controlling the style-vs-corruption confound is a rigor point, not a weakness).

## NEW EXP B — Untrained-floor gate (rebuts "it's just re-tokenization / generic prompting")
Official frozen GR-DUET, held-out 601–1200, n=600 paired, vs SCFE +7.83/+5.28:
- paraphrase (flan-T5-base, untrained): moira +0.67, sheldon +0.33 (both n.s.)
- generic zero-shot canonicalize (flan-T5-base, untrained, SCFE prompt): moira +0.67, sheldon −0.33 (both n.s.)
→ the SAME architecture UNTRAINED recovers ~0; per-user training is necessary.

## NEW EXP C — Small-LLM head-to-head + operational table (rebuts "the LLM oracle already matches → you just distill an LLM")
Same harness/ids. ΔSR (moira / sheldon):
- flan-T5-base UNTRAINED few-shot (6 of the user's own pairs): **−13.67 (p=6e-9, HURTS)** / −2.33 (n.s.) — T5 can't in-context-learn.
- Qwen2.5-VL-7B zero-shot: +1.17 / +1.83 (n.s.)
- Qwen2.5-VL-7B few-shot: **+7.00 (p=3e-5)** / +1.83 (n.s.)
- **SCFE (trained, 248M): +7.83 / +5.28**
Operational table: SCFE flan-T5-base **247.6M params / 1.08 GB VRAM / 460ms p50**; Qwen-VL **8292M / 16.7 GB / 433ms** (33× params, 15× VRAM); LLM-oracle cost (token-count estimate × pricing) **Haiku $0.31, Sonnet $0.94, Opus $1.56 per 1k instructions**; SCFE **$0 local, offline, private**.
→ Claim: same-arch untrained fails (training necessary); the ONLY thing approaching SCFE is a 33× larger 7B LLM that ties on moira but trails on sheldon. SCFE matches/beats it at 1/33 the footprint, $0/offline.
HONEST: a 7B LLM few-shot CAN match SCFE on the most-OOD user (moira), so SR-superiority over a large LLM is NOT absolute — lead with efficiency (1/33 params, $0, offline, private) + winning on sheldon, not "we beat all LLMs on SR".

## NEW EXP D — Navigator-FT honesty arm (rebuts "no competing method run" AND "just fine-tune the navigator")
Warm-start the OFFICIAL ckpt, fine-tune on moira styled paths 1–600 (1000 iters, ~91 min, `--fix_pano_embedding`). Eval the FT navigator on held-out raw styled, vs the official frozen navigator:
- **nav-FT: moira (trained user) +4.67 (p=0.017) BUT rachel (forgetting) −2.67**.
- **SCFE: moira +7.83 / rachel +0.06 (zero forgetting)**.
→ nav-FT (+4.67) does NOT beat SCFE (+7.83); SCFE wins on the trained user AND has zero forgetting AND costs minutes vs 91 min + a 2 GB checkpoint PER USER and breaks frozen-checkpoint composability. "Intervene on the input, not the navigator" is now an empirical result, not an assertion. HONEST: 1000 iters is a modest FT (longer FT trades more moira gain for more rachel forgetting); clean-R2R catastrophic-forgetting eval deferred.

## v2 CLAIM/FRAMING REVISIONS (apply across abstract/intro/discussion)
1. SOFTEN "reaching the LLM-oracle ceiling (109%)" → it is split-dependent; state honestly "statistically matches the LLM-oracle/clean baseline (parity)" and "matches a far larger LLM at 1/33 the footprint". Do NOT lead with 109%.
2. QUALIFY "gains monotone in style-OOD severity" → holds in Residential; breaks in Non-residential (keith +3.44 > sheldon +2.50). Say "monotone in Residential".
3. "no text channel" → "no persistent **text-memory** channel" (GR-DUET HAS a BERT instruction encoder; only its persistent graph memory is text-free).
4. MODE=self (+4.00) is 1-seed vs MODE=all (+3.23) 3-seed-mean — note this is not power-matched.
5. NEW headline framing: SCFE is the Pareto-optimal style front-end — it (i) recovers a DIFFERENT generator's styling to parity (not inverting its own transform), (ii) beats the same-architecture untrained model and a 33× larger LLM and navigator fine-tuning, (iii) at 248M / $0 / offline / zero navigator gradient / zero forgetting.
6. Replace the TODO teaser placeholder note with a real caption (figure still to be drawn).

## v2 NEW TABLES to add in Experiments
- Tab cross-gen: IR2R standard/styled-Qwen/scfe-Qwen (the 3 arms above) + invertibility line.
- Tab baselines: the untrained-floor + small-LLM head-to-head (paraphrase, generic-zs, flan-T5 few-shot, Qwen zero/few, SCFE) with ΔSR + McNemar, moira & sheldon.
- Tab ops: Method | params(M) | VRAM(GB) | latency p50/p95 | $/1k (Haiku/Sonnet/Opus) | offline | on-device.
- Tab nav-FT: nav-FT vs SCFE on trained-user ΔSR / forgetting / cost / composability.
