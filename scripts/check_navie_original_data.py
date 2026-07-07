#!/usr/bin/env python3
"""Check whether contribution3 NavIE data is based on original VLN-CE text.

This guard is intentionally narrow: it verifies the current NavIE-v2 VLN-CE
text maps against the official VLN-CE/R2R-CE val_unseen instruction_text. It
also reports overlap with copied SCFE/style maps so those legacy baselines are
not accidentally used as contribution3 original-instruction evidence.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List


def clean_spaces(text: str) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    text = re.sub(r"\band\s+and\b", "and", text, flags=re.I)
    text = re.sub(r"\bin\s+to\b", "into", text, flags=re.I)
    return text


def episode_keys(ep: Dict) -> List[str]:
    instr = ep.get("instruction") or {}
    out = []
    if isinstance(instr, dict):
        out.append(instr.get("instruction_id"))
    out.extend([ep.get("episode_id"), ep.get("trajectory_id")])
    return [str(x) for x in out if x is not None]


def load_json(path: Path) -> Dict[str, str]:
    return {str(k): str(v) for k, v in json.load(open(path)).items()}


def load_official(path: Path) -> Dict[str, str]:
    with gzip.open(path, "rt") as f:
        blob = json.load(f)
    out: Dict[str, str] = {}
    for ep in blob["episodes"]:
        keys = episode_keys(ep)
        if not keys:
            raise ValueError(f"episode has no usable id: {ep.get('episode_id')}")
        out[keys[0]] = ep["instruction"]["instruction_text"]
    return out


def count_same(a: Dict[str, str], b: Dict[str, str]) -> int:
    ids = set(a) & set(b)
    return sum(a[i].strip().lower() == b[i].strip().lower() for i in ids)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"FAIL: {message}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--split", default="val_unseen")
    parser.add_argument(
        "--navie-dir",
        type=Path,
        default=None,
        help="NavIE text-map directory to verify; defaults to experiments/navie_vlnce.",
    )
    args = parser.parse_args()

    root = args.root
    official_path = (
        root
        / "third_party/VLN-CE/data/datasets/R2R_VLNCE_v1-3_preprocessed"
        / args.split
        / f"{args.split}.json.gz"
    )
    navie_dir = args.navie_dir or (root / "experiments/navie_vlnce")
    official = load_official(official_path)
    clean = load_json(navie_dir / f"{args.split}_clean_text.json")
    c00 = load_json(navie_dir / "navie_vla_c00_applied_text.json")
    c04 = load_json(navie_dir / "navie_vla_c04_applied_text.json")

    ids = set(official)
    require(ids == set(clean), "NavIE clean ids do not match official VLN-CE ids")
    require(ids == set(c00), "NavIE c00 ids do not match official VLN-CE ids")
    require(ids == set(c04), "NavIE c04 ids do not match official VLN-CE ids")

    clean_exact_diff = sum(clean[i] != official[i] for i in ids)
    c00_clean_diff = sum(c00[i] != clean_spaces(official[i]) for i in ids)
    c04_changed = sum(c04[i].strip().lower() != c00[i].strip().lower() for i in ids)

    require(clean_exact_diff == 0, "NavIE clean map is not exact official instruction_text")
    require(c00_clean_diff == 0, "NavIE c00 is not whitespace-normalized official text")

    print("PASS: NavIE-v2 VLN-CE source is official original instruction_text")
    print(f"official episodes: {len(official)}")
    print(f"clean vs official exact diff: {clean_exact_diff}")
    print(f"c00 vs whitespace-normalized official diff: {c00_clean_diff}")
    print(f"c04 changed vs c00: {c04_changed}")

    style_maps = [
        ("vlnce_scfe clean", root / "experiments/vlnce_scfe/val_unseen_clean_text.json"),
        ("vlnce_scfe styled", root / "experiments/vlnce_scfe/val_unseen_styled_text.json"),
        ("vlnce_scfe scfe", root / "experiments/vlnce_scfe/val_unseen_scfe_text.json"),
    ]
    print("\nLegacy style-map overlap with NavIE c00:")
    for label, path in style_maps:
        if not path.exists():
            print(f"  {label}: missing")
            continue
        obj = load_json(path)
        overlap = len(set(c00) & set(obj))
        same = count_same(c00, obj)
        print(f"  {label}: overlap={overlap} same_as_navie_c00={same} diff={overlap - same}")

    print("\nDo not use experiments/*_scfe or zero_shot_gsavln as contribution3 original-instruction evidence.")


if __name__ == "__main__":
    main()
