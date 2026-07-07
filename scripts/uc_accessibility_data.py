#!/usr/bin/env python3
"""Build synthetic accessibility-oriented held-out GSA-VLN inputs.

The generated records stay aligned to the 600 held-out ids used by
experiments/duet_style/per_ep_canon_<user>_raw. These are synthetic
accessibility/disfluency stress tests, not clinical participant data.
"""
from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

from uc_common import (
    C2,
    UC_ROOT,
    USERS,
    ensure_dirs,
    heldout_ids,
    heldout_raw_text,
    read_json,
    write_json,
    write_jsonl,
)

VARIANTS = ["l2_like", "fragmented", "self_correction", "ambiguous_or_missing"]
ACCESS_ROOT = UC_ROOT / "accessibility"
EXP3 = C2 / "experiments" / "exp3"

DIRECTIONS = ["left", "right", "straight", "forward", "back", "backward", "up", "down", "upstairs", "downstairs"]
LEFT_RIGHT = ["left", "right"]

LANDMARK_PHRASES = [
    "living room",
    "dining room",
    "bedroom",
    "bathroom",
    "kitchen",
    "hallway",
    "hall",
    "corridor",
    "foyer",
    "stairs",
    "steps",
    "staircase",
    "doorway",
    "glass door",
    "door",
    "couch",
    "sofa",
    "settee",
    "table",
    "chair",
    "counter",
    "cabinet",
    "fireplace",
    "window",
    "entryway",
    "room",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--users", nargs="+", default=USERS, choices=USERS)
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]


def squeeze(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([,.;])", r"\1", text)
    return text


def cap_sentence(text: str) -> str:
    text = squeeze(text)
    if not text:
        return text
    return text[0].upper() + text[1:]


def l2_like(canonical: str) -> str:
    text = canonical.lower()
    replacements = [
        (r"\bwalk through the\b", "go by"),
        (r"\bwalk through\b", "go by"),
        (r"\bwalk down the\b", "go down"),
        (r"\bwalk down\b", "go down"),
        (r"\bwalk past the\b", "go pass"),
        (r"\bwalk past\b", "go pass"),
        (r"\bcontinue down the\b", "go more down"),
        (r"\bcontinue down\b", "go more down"),
        (r"\bcontinue\b", "go more"),
        (r"\benter the\b", "go in"),
        (r"\benter\b", "go in"),
        (r"\bgo down the\b", "go down"),
        (r"\bgo up the\b", "go up"),
        (r"\bturn\b", "make turn"),
        (r"\binto the\b", "in"),
        (r"\binto\b", "in"),
        (r"\bthrough the\b", "by"),
        (r"\bthrough\b", "by"),
        (r"\bpast the\b", "pass"),
        (r"\bpast\b", "pass"),
        (r"\bhallway\b", "hall"),
        (r"\bliving room\b", "living room"),
        (r"\bstop\b", "stop there"),
    ]
    for pattern, repl in replacements:
        text = re.sub(pattern, repl, text)
    text = re.sub(r"\b(the|a|an)\b", "", text)
    text = re.sub(r"\band\b", "and then", text)
    text = squeeze(text)
    return cap_sentence(text)


def phrase_positions(text: str) -> list[tuple[int, str]]:
    low = text.lower()
    found: list[tuple[int, str]] = []
    for phrase in LANDMARK_PHRASES:
        for match in re.finditer(rf"\b{re.escape(phrase)}\b", low):
            found.append((match.start(), phrase))
    for direction in DIRECTIONS:
        for match in re.finditer(rf"\b{re.escape(direction)}\b", low):
            found.append((match.start(), direction))
    if re.search(r"\bstop\b", low):
        found.append((len(low), "stop"))
    found.sort(key=lambda x: x[0])

    parts: list[str] = []
    for _, part in found:
        if parts and parts[-1] == part:
            continue
        if part == "hallway" and parts and parts[-1] == "hall":
            parts[-1] = "hallway"
            continue
        if part == "hall" and parts and parts[-1] == "hallway":
            continue
        parts.append(part)
    return [(i, p) for i, p in enumerate(parts)]


def fragmented(canonical: str) -> str:
    chunks: list[str] = []
    for sent in split_sentences(canonical):
        parts = [part for _, part in phrase_positions(sent)]
        if not parts:
            fallback = sent.lower()
            fallback = re.sub(r"\b(walk|go|continue|enter|turn|through|into|the|a|an|and|then)\b", " ", fallback)
            fallback = squeeze(fallback)
            if fallback:
                parts = [fallback]
        chunks.extend(parts)
    if not chunks or chunks[-1] != "stop":
        if "stop" in canonical.lower():
            chunks.append("stop")
    return ". ".join(chunks).strip(". ") + "."


def first_left_right(text: str) -> tuple[str | None, int]:
    low = text.lower()
    matches = [(m.start(), m.group(0)) for m in re.finditer(r"\b(left|right)\b", low)]
    if not matches:
        return None, -1
    matches.sort()
    return matches[0][1], 0


def left_right_sequence(text: str) -> list[str]:
    return re.findall(r"\b(left|right)\b", text.lower())


def self_correction(canonical: str) -> tuple[str, dict]:
    expected, index = first_left_right(canonical)
    if expected:
        false_dir = "right" if expected == "left" else "left"
        pattern = re.compile(rf"\b{expected}\b", re.IGNORECASE)
        corrected = pattern.sub(f"{false_dir}, no, {expected}", canonical, count=1)
        return corrected, {
            "expected_direction": expected,
            "false_direction": false_dir,
            "target_direction_index": index,
            "target_left_right_sequence": left_right_sequence(canonical),
        }

    corrected = "Go forward, no, keep going. " + canonical
    return corrected, {
        "expected_direction": None,
        "false_direction": "forward",
        "target_direction_index": -1,
        "target_left_right_sequence": left_right_sequence(canonical),
    }


def remove_first_direction(text: str) -> tuple[str, str | None]:
    for direction in LEFT_RIGHT:
        pattern = re.compile(rf"\bturn\s+{direction}\b", re.IGNORECASE)
        if pattern.search(text):
            return pattern.sub("turn somewhere", text, count=1), direction
    for direction in DIRECTIONS:
        pattern = re.compile(rf"\b{direction}\b", re.IGNORECASE)
        if pattern.search(text):
            return pattern.sub("somewhere", text, count=1), direction
    return "Some navigation detail is missing. " + text, None


def conflict_first_direction(text: str) -> tuple[str, dict]:
    expected, index = first_left_right(text)
    if expected:
        other = "right" if expected == "left" else "left"
        pattern = re.compile(rf"\b{expected}\b", re.IGNORECASE)
        return pattern.sub(f"{expected} or {other}", text, count=1), {
            "expected_direction": expected,
            "conflicting_direction": other,
            "target_direction_index": index,
        }
    return "Go straight or turn around, then " + text[0].lower() + text[1:], {
        "expected_direction": None,
        "conflicting_direction": "straight_or_turn_around",
        "target_direction_index": -1,
    }


def ambiguous_or_missing(canonical: str, ordinal: int) -> tuple[str, dict]:
    if ordinal % 2 == 0:
        text, omitted = remove_first_direction(canonical)
        return text, {
            "has_missing_info": True,
            "has_conflict": False,
            "omitted_direction": omitted,
            "conflict": {},
        }
    text, info = conflict_first_direction(canonical)
    return text, {
        "has_missing_info": False,
        "has_conflict": True,
        "omitted_direction": None,
        "conflict": info,
    }


def variant_record(user: str, eid: str, raw: str, canonical: str, variant: str, ordinal: int) -> dict:
    flags = {
        "has_missing_info": False,
        "has_conflict": False,
        "has_self_correction": False,
        "expected_conservative_behavior": False,
    }
    extra: dict = {}
    canonical_target = canonical

    if variant == "l2_like":
        access_text = l2_like(canonical)
    elif variant == "fragmented":
        access_text = fragmented(canonical)
    elif variant == "self_correction":
        access_text, extra = self_correction(canonical)
        flags["has_self_correction"] = True
    elif variant == "ambiguous_or_missing":
        access_text, extra = ambiguous_or_missing(canonical, ordinal)
        flags["has_missing_info"] = bool(extra["has_missing_info"])
        flags["has_conflict"] = bool(extra["has_conflict"])
        flags["expected_conservative_behavior"] = True
        canonical_target = None
    else:
        raise ValueError(f"unknown variant: {variant}")

    return {
        "episode_id": eid,
        "source_user": user,
        "accessibility_variant": variant,
        "original_styled_raw_instruction": raw,
        "accessibility_instruction": access_text,
        "canonical_target_if_recoverable": canonical_target,
        "flags": flags,
        "variant_metadata": extra,
        "generation_note": "synthetic accessibility/disfluency stress test aligned to duet_style held-out ids",
    }


def count_flags(records: Iterable[dict]) -> dict:
    rows = list(records)
    flags = Counter()
    for row in rows:
        for key, value in row["flags"].items():
            if value:
                flags[key] += 1
    return {"n": len(rows), **dict(flags)}


def main() -> None:
    args = parse_args()
    ensure_dirs()
    ACCESS_ROOT.mkdir(parents=True, exist_ok=True)

    all_records: list[dict] = []
    by_user_variant: dict[tuple[str, str], list[dict]] = {}
    for user in args.users:
        raw = heldout_raw_text(user)
        canon = read_json(EXP3 / f"{user}_oracle_test.json")
        ids = heldout_ids(user)
        missing = [eid for eid in ids if eid not in raw or eid not in canon]
        if missing:
            raise KeyError(f"{user}: held-out ids missing raw/oracle canonical pairs; first={missing[:3]}")
        for variant in VARIANTS:
            rows = [
                variant_record(user, eid, raw[eid], canon[eid], variant, ordinal)
                for ordinal, eid in enumerate(ids)
            ]
            by_user_variant[(user, variant)] = rows
            all_records.extend(rows)

            id2instruction = {row["episode_id"]: row["accessibility_instruction"] for row in rows}
            write_json(id2instruction, ACCESS_ROOT / f"Residential_{user}_{variant}.json")
            write_json(rows, ACCESS_ROOT / f"Residential_{user}_{variant}_records.json")

    write_json(all_records, ACCESS_ROOT / "accessibility_records.json")
    write_jsonl(all_records, ACCESS_ROOT / "accessibility_records.jsonl")
    summary = {
        "users": args.users,
        "variants": VARIANTS,
        "n_records": len(all_records),
        "records_per_user_variant": {
            f"{user}/{variant}": count_flags(rows)
            for (user, variant), rows in sorted(by_user_variant.items())
        },
        "hard_constraints": {
            "heldout_ids": "duet_style 600 ids per source_user",
            "baseline": "experiments/duet_style/per_ep_canon_<user>_raw",
            "navigator": "official_ckpt/gsa_r2r_grduet_finetuned.pt + NO_MEMORY=1",
            "scope": "GSA-VLN / GR-DUET only",
        },
        "scope_note": "Synthetic accessibility/disfluency evaluation; not a clinical participant-population experiment.",
        "canonical_target_source": "experiments/exp3/<user>_oracle_test.json, used only as recoverable synthetic target text and not as a baseline control",
    }
    write_json(summary, ACCESS_ROOT / "accessibility_generation_summary.json")
    print(f"wrote {len(all_records)} records under {ACCESS_ROOT}")


if __name__ == "__main__":
    main()
