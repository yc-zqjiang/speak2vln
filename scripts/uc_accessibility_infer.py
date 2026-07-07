#!/usr/bin/env python3
"""Generate rewrites for synthetic accessibility-oriented GSA-VLN arms."""
from __future__ import annotations

import argparse
import os
import re
from collections import defaultdict
from pathlib import Path

os.environ.pop("HF_HUB_OFFLINE", None)
os.environ.pop("TRANSFORMERS_OFFLINE", None)

import torch
from transformers import AutoTokenizer, T5ForConditionalGeneration

from uc_accessibility_data import ACCESS_ROOT, VARIANTS
from uc_common import PREFIX, UC_ROOT, USERS, arm_model_dir, ensure_dirs, read_json, write_json
from uc_infer import clean_generation

ARMS = ["prompt_rewrite", "universal_converger"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--users", nargs="+", default=USERS, choices=USERS)
    p.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS)
    p.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--max-length", type=int, default=200)
    p.add_argument("--num-beams", type=int, default=4)
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def tag_for(user: str, variant: str, arm: str) -> str:
    return f"access_{user}_{variant}_{arm}"


def rewrite_path(tag: str) -> Path:
    return UC_ROOT / "rewrites" / f"{tag}.json"


def normalize_spacing(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([,.;])", r"\1", text)
    text = re.sub(r"\s+([.!?])", r"\1", text)
    return text


def sentence_case(text: str) -> str:
    text = normalize_spacing(text)
    if not text:
        return text
    pieces = []
    for part in re.split(r"([.!?]\s*)", text):
        if not part or re.fullmatch(r"[.!?]\s*", part):
            pieces.append(part)
            continue
        stripped = part.lstrip()
        prefix = part[: len(part) - len(stripped)]
        pieces.append(prefix + stripped[:1].upper() + stripped[1:])
    out = "".join(pieces)
    if out[-1] not in ".!?":
        out += "."
    return out


def resolve_self_corrections(text: str) -> str:
    low = text
    for good, bad in [("left", "right"), ("right", "left"), ("straight", "back"), ("forward", "back")]:
        low = re.sub(rf"\b{bad}\s*,?\s*no\s*,?\s*(?:turn\s+)?{good}\b", f"{good}", low, flags=re.IGNORECASE)
        low = re.sub(rf"\bturn\s+{bad}\s*,?\s*no\s*,?\s*(?:turn\s+)?{good}\b", f"turn {good}", low, flags=re.IGNORECASE)
    low = re.sub(r"\bgo forward\s*,?\s*no\s*,?\s*keep going\b", "continue forward", low, flags=re.IGNORECASE)
    return low


def prompt_rewrite(text: str, variant: str) -> str:
    out = text.lower()
    out = resolve_self_corrections(out)
    replacements = [
        (r"\bgo by\b", "walk through"),
        (r"\bgo pass\b", "walk past"),
        (r"\bgo in\b", "enter"),
        (r"\bgo more down\b", "continue down"),
        (r"\bgo more\b", "continue"),
        (r"\bmake turn\b", "turn"),
        (r"\bstop there\b", "stop"),
        (r"\bhall\b", "hallway"),
    ]
    for pattern, repl in replacements:
        out = re.sub(pattern, repl, out)

    if variant == "fragmented":
        pieces = [p.strip(" .") for p in re.split(r"[.;]+", out) if p.strip(" .")]
        normalized: list[str] = []
        for piece in pieces:
            if piece in {"left", "right"}:
                normalized.append(f"turn {piece}")
            elif piece == "stop":
                normalized.append("stop")
            elif piece in {"up", "down", "upstairs", "downstairs"}:
                normalized.append(f"go {piece}")
            else:
                normalized.append(piece)
        out = ". ".join(normalized)

    if variant == "ambiguous_or_missing":
        # Preserve uncertainty instead of choosing a direction or landmark.
        out = re.sub(r"\bturn somewhere\b", "turn somewhere unclear", out)
        out = re.sub(r"\bleft or right\b", "left or right", out)
        out = re.sub(r"\bgo straight or turn around\b", "go straight or turn around", out)

    out = re.sub(r"\band then and then\b", "and then", out)
    out = normalize_spacing(out)
    return sentence_case(out)


def load_records(user: str, variant: str) -> list[dict]:
    path = ACCESS_ROOT / f"Residential_{user}_{variant}_records.json"
    if not path.exists():
        raise FileNotFoundError(f"accessibility records not found: {path}. Run scripts/uc_accessibility_data.py first.")
    return read_json(path)


def run_prompt_arm(user: str, variant: str, records: list[dict], force: bool) -> None:
    tag = tag_for(user, variant, "prompt_rewrite")
    out_path = rewrite_path(tag)
    if out_path.exists() and not force:
        print(f"rewrite exists, skipping: {out_path}")
        return
    rewrites = {
        row["episode_id"]: prompt_rewrite(row["accessibility_instruction"], variant)
        for row in records
    }
    write_json(rewrites, out_path)
    write_json(
        {
            "tag": tag,
            "source_user": user,
            "variant": variant,
            "arm": "prompt_rewrite",
            "method": "deterministic_prompt_style_rule_rewrite_no_canonical_lookup",
            "input_records": str(ACCESS_ROOT / f"Residential_{user}_{variant}_records.json"),
            "n": len(rewrites),
        },
        UC_ROOT / "rewrites" / f"{tag}.meta.json",
    )
    print(f"wrote {out_path} ({len(rewrites)})")


def run_universal_user(
    user: str,
    variant_records: dict[str, list[dict]],
    selected_variants: list[str],
    batch_size: int,
    max_length: int,
    num_beams: int,
    force: bool,
) -> None:
    pending = []
    for variant in selected_variants:
        tag = tag_for(user, variant, "universal_converger")
        out_path = rewrite_path(tag)
        if out_path.exists() and not force:
            print(f"rewrite exists, skipping: {out_path}")
            continue
        pending.append((variant, tag, out_path))
    if not pending:
        return

    model_path = arm_model_dir(f"{user}_louo_universal")
    if not model_path.exists():
        raise FileNotFoundError(f"LOUO universal model not found for {user}: {model_path}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"loading {model_path} for accessibility universal_converger user={user} device={device}", flush=True)
    tok = AutoTokenizer.from_pretrained(model_path)
    model = T5ForConditionalGeneration.from_pretrained(model_path).to(device).eval()

    with torch.no_grad():
        for variant, tag, out_path in pending:
            records = variant_records[variant]
            ids = [row["episode_id"] for row in records]
            inputs = [row["accessibility_instruction"] for row in records]
            gen: dict[str, str] = {}
            for start in range(0, len(ids), batch_size):
                chunk_ids = ids[start : start + batch_size]
                chunk_text = inputs[start : start + batch_size]
                enc = tok(
                    [PREFIX + text for text in chunk_text],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                ).to(device)
                out = model.generate(
                    **enc,
                    max_length=max_length,
                    num_beams=num_beams,
                    early_stopping=True,
                )
                for eid, seq in zip(chunk_ids, out):
                    gen[eid] = clean_generation(tok.decode(seq, skip_special_tokens=True))
            if set(gen) != set(ids):
                raise AssertionError(f"{tag}: generated id mismatch")
            write_json(gen, out_path)
            write_json(
                {
                    "tag": tag,
                    "source_user": user,
                    "variant": variant,
                    "arm": "universal_converger",
                    "method": "existing_louo_universal_model_applied_to_synthetic_accessibility_inputs",
                    "model": str(model_path),
                    "training_data": "existing <source_user>_louo_universal; trained on the four non-target users only",
                    "target_accessibility_labels_used_for_training": False,
                    "input_records": str(ACCESS_ROOT / f"Residential_{user}_{variant}_records.json"),
                    "n": len(gen),
                    "num_beams": num_beams,
                },
                UC_ROOT / "rewrites" / f"{tag}.meta.json",
            )
            print(f"wrote {out_path} ({len(gen)})")


def main() -> None:
    args = parse_args()
    ensure_dirs()
    (UC_ROOT / "rewrites").mkdir(parents=True, exist_ok=True)
    grouped: dict[str, dict[str, list[dict]]] = defaultdict(dict)
    for user in args.users:
        for variant in args.variants:
            grouped[user][variant] = load_records(user, variant)

    if "prompt_rewrite" in args.arms:
        for user in args.users:
            for variant in args.variants:
                run_prompt_arm(user, variant, grouped[user][variant], args.force)

    if "universal_converger" in args.arms:
        for user in args.users:
            run_universal_user(
                user,
                grouped[user],
                args.variants,
                args.batch_size,
                args.max_length,
                args.num_beams,
                args.force,
            )


if __name__ == "__main__":
    main()
