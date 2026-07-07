#!/usr/bin/env python3
"""Summarize synthetic accessibility-oriented GSA-VLN evaluations."""
from __future__ import annotations

import argparse
import csv
import math
import re
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

from uc_accessibility_data import ACCESS_ROOT, VARIANTS
from uc_accessibility_infer import ARMS, tag_for
from uc_common import (
    DIR_TOKENS,
    ORD_TOKENS,
    UC_ROOT,
    USERS,
    arm_per_ep_dir,
    changed_ratio,
    existing_validation_dir,
    paired_stats,
    read_json,
    styled_baseline_dir,
    tokenize,
    token_count,
    write_json,
)

LANDMARK_GROUPS = {
    "hallway": ["hallway", "hall", "corridor"],
    "living_room": ["living room", "living", "parlor", "salon"],
    "dining_room": ["dining room"],
    "kitchen": ["kitchen", "culinary"],
    "bedroom": ["bedroom", "chamber"],
    "bathroom": ["bathroom", "lavatory", "restroom"],
    "stairs": ["stairs", "steps", "staircase"],
    "doorway": ["doorway", "door"],
    "glass_door": ["glass door"],
    "couch": ["couch", "sofa", "settee"],
    "table": ["table"],
    "chair": ["chair"],
    "counter": ["counter"],
    "cabinet": ["cabinet"],
    "fireplace": ["fireplace"],
    "window": ["window"],
    "entryway": ["entryway", "foyer"],
    "room": ["room"],
}

UNCERTAINTY = {"or", "maybe", "unclear", "somewhere", "unsure", "not", "either"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--users", nargs="+", default=USERS, choices=USERS)
    p.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS)
    p.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS)
    p.add_argument("--out", default=str(UC_ROOT / "reports" / "accessibility_summary.md"))
    return p.parse_args()


def fmt(x: float | None) -> str:
    return "" if x is None else f"{x:.2f}"


def signed(x: float | None) -> str:
    return "" if x is None else f"{x:+.2f}"


def pval(x: float | None) -> str:
    return "" if x is None else f"{x:.4g}"


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    out.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(out)


def left_right_sequence(text: str) -> list[str]:
    return re.findall(r"\b(left|right)\b", text.lower())


def direction_sequence(text: str) -> list[str]:
    toks = tokenize(text)
    return [t for t in toks if t in DIR_TOKENS]


def landmark_counts(text: str) -> Counter:
    low = " " + re.sub(r"\s+", " ", text.lower()) + " "
    counts: Counter = Counter()
    for group, aliases in LANDMARK_GROUPS.items():
        group_count = 0
        for alias in aliases:
            group_count = max(group_count, len(re.findall(rf"\b{re.escape(alias)}\b", low)))
        if group_count:
            counts[group] = group_count
    return counts


def count_drop(reference: str, candidate: str, vocab: set[str]) -> bool:
    return token_count(candidate, vocab) < token_count(reference, vocab)


def landmark_drop(reference: str, candidate: str) -> bool:
    ref = landmark_counts(reference)
    cand = landmark_counts(candidate)
    return any(cand[group] < count for group, count in ref.items())


def left_right_flip(reference: str, candidate: str) -> bool:
    ref_seq = left_right_sequence(reference)
    cand_seq = left_right_sequence(candidate)
    if not ref_seq or not cand_seq:
        return False
    limit = min(len(ref_seq), len(cand_seq))
    return any(ref_seq[i] != cand_seq[i] for i in range(limit))


def load_records(user: str, variant: str) -> dict[str, dict]:
    records = read_json(ACCESS_ROOT / f"Residential_{user}_{variant}_records.json")
    return {row["episode_id"]: row for row in records}


def reference_text(row: dict) -> str:
    return row["canonical_target_if_recoverable"] or row["accessibility_instruction"]


def pct(num: int, den: int) -> float:
    return 0.0 if den == 0 else 100.0 * num / den


def added_landmark(reference_input: str, candidate: str) -> bool:
    src = landmark_counts(reference_input)
    cand = landmark_counts(candidate)
    return any(cand[group] > src.get(group, 0) for group in cand)


def added_direction(reference_input: str, candidate: str) -> bool:
    for direction in DIR_TOKENS:
        if token_count(candidate, {direction}) > token_count(reference_input, {direction}):
            return True
    return False


def conflict_chose_side(row: dict, candidate: str) -> bool:
    if not row["flags"].get("has_conflict"):
        return False
    cand_toks = set(tokenize(candidate))
    if cand_toks & UNCERTAINTY:
        return False
    info = row.get("variant_metadata", {}).get("conflict", {})
    expected = info.get("expected_direction")
    conflicting = info.get("conflicting_direction")
    if expected in {"left", "right"} and conflicting in {"left", "right"}:
        has_expected = expected in cand_toks
        has_conflicting = conflicting in cand_toks
        return has_expected ^ has_conflicting
    return False


def conservative_behavior(row: dict, candidate: str) -> tuple[bool, bool, bool, bool]:
    inp = row["accessibility_instruction"]
    dir_add = added_direction(inp, candidate)
    lm_add = added_landmark(inp, candidate)
    chose = conflict_chose_side(row, candidate)
    conservative = not dir_add and not lm_add and not chose
    return conservative, dir_add, lm_add, chose


def text_metrics(records: dict[str, dict], rewrites: dict[str, str], ids: Iterable[str]) -> dict:
    ids = [eid for eid in ids if eid in records and eid in rewrites]
    input_text = {eid: records[eid]["accessibility_instruction"] for eid in ids}
    arm_text = {eid: rewrites[eid] for eid in ids}
    changed = changed_ratio(input_text, arm_text, ids)

    dir_drop = ord_drop = lm_drop = lr_flip = lr_n = 0
    self_n = self_ok = 0
    amb_n = amb_cons = amb_dir_add = amb_lm_add = amb_chose = 0
    for eid in ids:
        row = records[eid]
        cand = rewrites[eid]
        ref = reference_text(row)
        if count_drop(ref, cand, DIR_TOKENS):
            dir_drop += 1
        if count_drop(ref, cand, ORD_TOKENS):
            ord_drop += 1
        if landmark_drop(ref, cand):
            lm_drop += 1
        if left_right_sequence(ref):
            lr_n += 1
            if left_right_flip(ref, cand):
                lr_flip += 1
        if row["flags"].get("has_self_correction"):
            target_seq = row.get("variant_metadata", {}).get("target_left_right_sequence") or left_right_sequence(ref)
            if target_seq:
                self_n += 1
                if left_right_sequence(cand) == target_seq:
                    self_ok += 1
        if row["flags"].get("expected_conservative_behavior"):
            amb_n += 1
            conservative, dir_add, lm_add, chose = conservative_behavior(row, cand)
            amb_cons += int(conservative)
            amb_dir_add += int(dir_add)
            amb_lm_add += int(lm_add)
            amb_chose += int(chose)

    return {
        "changed": changed,
        "dir_drop": pct(dir_drop, len(ids)),
        "ord_drop": pct(ord_drop, len(ids)),
        "landmark_drop": pct(lm_drop, len(ids)),
        "left_right_flip": pct(lr_flip, lr_n),
        "left_right_n": lr_n,
        "self_correction_n": self_n,
        "self_correction_accuracy": pct(self_ok, self_n),
        "ambiguous_n": amb_n,
        "conservative": pct(amb_cons, amb_n),
        "added_direction": pct(amb_dir_add, amb_n),
        "added_landmark": pct(amb_lm_add, amb_n),
        "conflict_chose_side": pct(amb_chose, amb_n),
    }


def row_for(user: str, variant: str, arm: str) -> dict | None:
    tag = tag_for(user, variant, arm)
    pe_dir = arm_per_ep_dir(tag)
    rewrite_path = UC_ROOT / "rewrites" / f"{tag}.json"
    if not existing_validation_dir(pe_dir) or not rewrite_path.exists():
        return None
    nav = paired_stats(styled_baseline_dir(user), pe_dir)
    records = load_records(user, variant)
    rewrites = read_json(rewrite_path)
    metrics = text_metrics(records, rewrites, nav["ids"])
    return {
        "user": user,
        "variant": variant,
        "arm": arm,
        "tag": tag,
        **{k: v for k, v in nav.items() if k != "ids"},
        **metrics,
    }


def pooled_by(rows: list[dict], keys: list[str]) -> list[dict]:
    pooled = []
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    for key, rs in sorted(groups.items()):
        if len(rs) < 2:
            continue
        total_n = sum(r["n"] for r in rs)
        fixed = sum(r["fixed"] for r in rs)
        broke = sum(r["broke"] for r in rs)
        discordant = fixed + broke
        chi2 = (abs(fixed - broke) - 1) ** 2 / discordant if discordant else 0.0
        p = math.erfc(math.sqrt(chi2 / 2)) if discordant else 1.0
        pooled_row = {
            "user": "POOLED",
            "variant": "",
            "arm": "",
            "tag": "pooled",
            "n": total_n,
            "styled_sr": sum(r["styled_sr"] * r["n"] for r in rs) / total_n,
            "arm_sr": sum(r["arm_sr"] * r["n"] for r in rs) / total_n,
            "delta": sum(r["delta"] * r["n"] for r in rs) / total_n,
            "fixed": fixed,
            "broke": broke,
            "mcnemar_p": p,
        }
        for k, value in zip(keys, key):
            pooled_row[k] = value
        for metric in [
            "changed",
            "dir_drop",
            "ord_drop",
            "landmark_drop",
            "left_right_flip",
            "self_correction_accuracy",
            "conservative",
            "added_direction",
            "added_landmark",
            "conflict_chose_side",
        ]:
            vals = [r[metric] for r in rs if r.get(metric) is not None]
            pooled_row[metric] = st.mean(vals) if vals else None
        for metric in ["left_right_n", "self_correction_n", "ambiguous_n"]:
            pooled_row[metric] = sum(r.get(metric, 0) for r in rs)
        pooled.append(pooled_row)
    return pooled


def nav_table(rows: list[dict]) -> str:
    body = []
    for r in rows:
        body.append(
            [
                r["user"],
                r["variant"],
                r["arm"],
                str(r["n"]),
                fmt(r["styled_sr"]),
                fmt(r["arm_sr"]),
                signed(r["delta"]),
                str(r["fixed"]),
                str(r["broke"]),
                pval(r["mcnemar_p"]),
            ]
        )
    return md_table(["user", "variant", "arm", "n", "styled SR", "arm SR", "delta", "fixed", "broke", "McNemar p"], body)


def faithfulness_table(rows: list[dict]) -> str:
    body = []
    for r in rows:
        body.append(
            [
                r["user"],
                r["variant"],
                r["arm"],
                fmt(r["changed"]),
                fmt(r["dir_drop"]),
                fmt(r["ord_drop"]),
                fmt(r["landmark_drop"]),
                fmt(r["left_right_flip"]),
                str(r.get("left_right_n", 0)),
            ]
        )
    return md_table(
        ["user", "variant", "arm", "changed", "direction drop", "ordinal drop", "landmark drop", "left/right flip", "LR n"],
        body,
    )


def self_correction_table(rows: list[dict]) -> str:
    body = []
    for r in rows:
        if r["variant"] != "self_correction":
            continue
        body.append([r["user"], r["arm"], str(r["self_correction_n"]), fmt(r["self_correction_accuracy"])])
    return md_table(["user", "arm", "n", "resolution accuracy"], body)


def conservative_table(rows: list[dict]) -> str:
    body = []
    for r in rows:
        if r["variant"] != "ambiguous_or_missing":
            continue
        body.append(
            [
                r["user"],
                r["arm"],
                str(r["ambiguous_n"]),
                fmt(r["conservative"]),
                fmt(r["added_direction"]),
                fmt(r["added_landmark"]),
                fmt(r["conflict_chose_side"]),
            ]
        )
    return md_table(
        ["user", "arm", "n", "conservative", "added direction", "added landmark", "conflict chose side"],
        body,
    )


def flag_stats(users: list[str], variants: list[str]) -> str:
    body = []
    for user in users:
        for variant in variants:
            records = load_records(user, variant).values()
            n = missing = conflict = self_corr = conservative = 0
            for row in records:
                n += 1
                flags = row["flags"]
                missing += int(flags.get("has_missing_info", False))
                conflict += int(flags.get("has_conflict", False))
                self_corr += int(flags.get("has_self_correction", False))
                conservative += int(flags.get("expected_conservative_behavior", False))
            body.append([user, variant, str(n), str(missing), str(conflict), str(self_corr), str(conservative)])
    return md_table(["user", "variant", "n", "missing", "conflict", "self-correction", "expected conservative"], body)


def existing_louo_summary(users: list[str]) -> dict:
    rows = []
    for user in users:
        pe_dir = arm_per_ep_dir(f"{user}_louo_universal")
        if existing_validation_dir(pe_dir):
            row = paired_stats(styled_baseline_dir(user), pe_dir)
            row["user"] = user
            rows.append(row)
    if not rows:
        return {}
    total_n = sum(r["n"] for r in rows)
    fixed = sum(r["fixed"] for r in rows)
    broke = sum(r["broke"] for r in rows)
    discordant = fixed + broke
    chi2 = (abs(fixed - broke) - 1) ** 2 / discordant if discordant else 0.0
    p = math.erfc(math.sqrt(chi2 / 2)) if discordant else 1.0
    return {
        "n": total_n,
        "styled_sr": sum(r["styled_sr"] * r["n"] for r in rows) / total_n,
        "arm_sr": sum(r["arm_sr"] * r["n"] for r in rows) / total_n,
        "delta": sum(r["delta"] * r["n"] for r in rows) / total_n,
        "fixed": fixed,
        "broke": broke,
        "mcnemar_p": p,
    }


def write_tsv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    keys = sorted(set().union(*(row.keys() for row in rows)))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    rows = []
    for user in args.users:
        for variant in args.variants:
            for arm in args.arms:
                row = row_for(user, variant, arm)
                if row is not None:
                    rows.append(row)

    pooled_variant_arm = pooled_by(rows, ["variant", "arm"])
    pooled_arm = pooled_by(rows, ["arm"])
    nav_rows = rows + pooled_variant_arm + pooled_arm
    faith_rows = pooled_variant_arm + pooled_arm
    self_rows = rows + pooled_by([r for r in rows if r["variant"] == "self_correction"], ["variant", "arm"])
    conservative_rows = rows + pooled_by([r for r in rows if r["variant"] == "ambiguous_or_missing"], ["variant", "arm"])

    louo = existing_louo_summary(args.users)
    access_uc = next((r for r in pooled_arm if r["arm"] == "universal_converger"), None)
    access_prompt = next((r for r in pooled_arm if r["arm"] == "prompt_rewrite"), None)
    compare_lines = []
    if louo:
        compare_lines.append(
            f"- Existing 5-user LOUO universal converger pooled delta: {signed(louo['delta'])} SR "
            f"(styled {fmt(louo['styled_sr'])}, arm {fmt(louo['arm_sr'])}, fixed {louo['fixed']}, broke {louo['broke']}, p={pval(louo['mcnemar_p'])})."
        )
    if access_uc:
        compare_lines.append(
            f"- Accessibility universal_converger pooled across generated variants: {signed(access_uc['delta'])} SR "
            f"(arm {fmt(access_uc['arm_sr'])}, fixed {access_uc['fixed']}, broke {access_uc['broke']}, p={pval(access_uc['mcnemar_p'])})."
        )
    if access_prompt:
        compare_lines.append(
            f"- Accessibility prompt_rewrite pooled across generated variants: {signed(access_prompt['delta'])} SR "
            f"(arm {fmt(access_prompt['arm_sr'])}, fixed {access_prompt['fixed']}, broke {access_prompt['broke']}, p={pval(access_prompt['mcnemar_p'])})."
        )
    if not compare_lines:
        compare_lines.append("- No completed LOUO/accessibility eval rows were found for comparison.")

    out = [
        "# GSA-VLN accessibility/disfluency generalization summary",
        "",
        "Scope: synthetic accessibility-oriented language variants on GSA-VLN / GR-DUET only.",
        "This is not a clinical participant-population experiment and should not be interpreted as one.",
        "",
        "All navigation rows compare against `experiments/duet_style/per_ep_canon_<user>_raw`, not the standard R2R baseline.",
        "New eval rows use `official_ckpt/gsa_r2r_grduet_finetuned.pt` with `NO_MEMORY=1` and the same 600 held-out ids per source user.",
        "The zero-shot control remains the existing `experiments/duet_style_zs/styled_baseline_zero_shot_summary.md`; these rows add a deterministic prompt_rewrite stress-test arm for the synthetic accessibility inputs.",
        "",
        "## Data And Flags",
        "",
        flag_stats(args.users, args.variants),
        "",
        "## Navigation Results",
        "",
        nav_table(nav_rows),
        "",
        "## Faithfulness And Safety Metrics",
        "",
        "For recoverable variants (`l2_like`, `fragmented`, `self_correction`), drop/flip rates are measured against the recoverable canonical target. For `ambiguous_or_missing`, they are measured against the ambiguous/missing input, and conservative behavior checks whether the rewrite avoids adding directions or landmarks or choosing one side of a conflict.",
        "",
        faithfulness_table(faith_rows),
        "",
        "## Self-Correction Resolution",
        "",
        self_correction_table(self_rows),
        "",
        "## Ambiguous Or Missing Conservative Behavior",
        "",
        conservative_table(conservative_rows),
        "",
        "## Contrast With Existing 5-User LOUO Universal Converger",
        "",
        "\n".join(compare_lines),
        "",
        "## Training And Leakage Notes",
        "",
        "- `prompt_rewrite` is deterministic and uses only each accessibility input string plus variant-level rewrite rules.",
        "- `universal_converger` reuses the existing `<source_user>_louo_universal` model, which was trained on the other four users' styled-to-canonical pairs. It does not train on the target accessibility test canonical labels.",
        "- `ambiguous_or_missing` canonical targets are intentionally set to null in the generated records because the target is not recoverable from the synthetic input alone.",
        "",
    ]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(out))
    write_json(rows, UC_ROOT / "reports" / "accessibility_summary.rows.json")
    write_tsv(rows, UC_ROOT / "reports" / "accessibility_summary.rows.tsv")
    print(f"wrote {out_path} with {len(rows)} completed eval rows")


if __name__ == "__main__":
    main()
