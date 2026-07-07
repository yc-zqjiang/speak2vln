#!/usr/bin/env python3
"""Unpaired weak adaptation via candidate reranking.

This method uses no target-user canonical labels. It generates multiple candidates
from the LOUO universal model and chooses the candidate that best preserves
direction/ordinal cues while avoiding obvious style-copy or degenerate outputs.
"""
from __future__ import annotations

import argparse
import os
import re
from collections import Counter

os.environ.pop("HF_HUB_OFFLINE", None)
os.environ.pop("TRANSFORMERS_OFFLINE", None)

import torch
from transformers import AutoTokenizer, T5ForConditionalGeneration

from uc_common import (
    DIR_TOKENS,
    ORD_TOKENS,
    PREFIX,
    UC_ROOT,
    USERS,
    arm_model_dir,
    arm_rewrite_file,
    ensure_dirs,
    heldout_raw_text,
    tokenize,
    token_count,
    write_json,
)
from uc_infer import clean_generation

STYLE_WORDS = set(
    """
    amble ambling saunter sauntering stroll strolling glide gliding traverse
    traversing proceed proceeding pivot veer halt parlor corridor culinary salon
    chamber starboard portside settee lavatory foyer ascend descend
    """.split()
)
CANONICAL_WORDS = set(
    """
    walk go turn enter exit continue stop hallway room kitchen bathroom bedroom
    living couch stairs doorway door left right straight forward past through
    """.split()
)
STOP = set(
    """
    a an and are as at be by for from in into is it of on or the then to with
    you your
    """.split()
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--target", required=True, choices=USERS)
    p.add_argument("--source-tag", default="", help="defaults to <target>_louo_universal")
    p.add_argument("--tag", default="", help="defaults to <target>_unpaired_rerank")
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--max-length", type=int, default=200)
    p.add_argument("--num-beams", type=int, default=8)
    p.add_argument("--num-return", type=int, default=4)
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def content_tokens(text: str) -> set[str]:
    return {t for t in tokenize(text) if len(t) > 2 and t not in STOP}


def repetition_penalty(text: str) -> float:
    toks = tokenize(text)
    if not toks:
        return 5.0
    counts = Counter(toks)
    repeats = sum(max(0, c - 2) for c in counts.values())
    return repeats / len(toks)


def score_candidate(raw: str, cand: str) -> float:
    raw_toks = tokenize(raw)
    cand_toks = tokenize(cand)
    if not cand_toks:
        return -1e9
    raw_len = max(1, len(raw_toks))
    ratio = len(cand_toks) / raw_len
    raw_content = content_tokens(raw)
    cand_content = content_tokens(cand)
    overlap = len(raw_content & cand_content) / max(1, len(raw_content))
    dir_drop = max(0, token_count(raw, DIR_TOKENS) - token_count(cand, DIR_TOKENS))
    ord_drop = max(0, token_count(raw, ORD_TOKENS) - token_count(cand, ORD_TOKENS))
    style_hits = sum(1 for t in cand_toks if t in STYLE_WORDS)
    canon_hits = sum(1 for t in cand_toks if t in CANONICAL_WORDS)
    length_penalty = abs(1.0 - ratio)
    if ratio < 0.45 or ratio > 1.85:
        length_penalty += 2.0
    copy_bonus = -0.35 if cand.strip().lower() == raw.strip().lower() else 0.0
    return (
        2.0 * overlap
        + 0.04 * canon_hits
        - 0.08 * style_hits
        - 2.5 * dir_drop
        - 2.5 * ord_drop
        - 0.7 * length_penalty
        - 1.0 * repetition_penalty(cand)
        + copy_bonus
    )


def main() -> None:
    args = parse_args()
    ensure_dirs()
    source_tag = args.source_tag or f"{args.target}_louo_universal"
    tag = args.tag or f"{args.target}_unpaired_rerank"
    out_path = arm_rewrite_file(tag)
    if out_path.exists() and not args.force:
        print(f"rewrite exists, skipping: {out_path}")
        return

    model_path = arm_model_dir(source_tag)
    raw = heldout_raw_text(args.target)
    ids = sorted(raw)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(
        f"target={args.target} tag={tag} source={source_tag} ids={len(ids)} "
        f"beams={args.num_beams} returns={args.num_return} device={device}",
        flush=True,
    )
    tok = AutoTokenizer.from_pretrained(model_path)
    model = T5ForConditionalGeneration.from_pretrained(model_path).to(device).eval()

    best: dict[str, str] = {}
    cand_dump: dict[str, list[dict]] = {}
    with torch.no_grad():
        for start in range(0, len(ids), args.batch_size):
            chunk = ids[start : start + args.batch_size]
            enc = tok(
                [PREFIX + raw[eid] for eid in chunk],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=args.max_length,
            ).to(device)
            out = model.generate(
                **enc,
                max_length=args.max_length,
                num_beams=args.num_beams,
                num_return_sequences=args.num_return,
                early_stopping=True,
            )
            decoded = [clean_generation(tok.decode(seq, skip_special_tokens=True)) for seq in out]
            for offset, eid in enumerate(chunk):
                cands = decoded[offset * args.num_return : (offset + 1) * args.num_return]
                # Keep deterministic order for ties and de-duplicate repeated beams.
                uniq = list(dict.fromkeys(cands))
                scored = [{"text": c, "score": score_candidate(raw[eid], c)} for c in uniq]
                scored.sort(key=lambda x: x["score"], reverse=True)
                best[eid] = scored[0]["text"] if scored else raw[eid]
                cand_dump[eid] = scored

    write_json(best, out_path)
    write_json(cand_dump, UC_ROOT / "candidates" / f"{tag}.json")
    write_json(
        {
            "target": args.target,
            "tag": tag,
            "source_tag": source_tag,
            "method": "candidate_reranking_no_target_labels",
            "num_beams": args.num_beams,
            "num_return": args.num_return,
            "n": len(best),
            "rewrite": str(out_path),
        },
        UC_ROOT / "rewrites" / f"{tag}.meta.json",
    )
    print(f"wrote {out_path} ({len(best)})")


if __name__ == "__main__":
    main()

