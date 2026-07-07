#!/usr/bin/env python3
"""Shared helpers for the GSA-VLN universal converger experiments."""
from __future__ import annotations

import glob
import json
import math
import os
import re
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

C2 = Path("/home/kj/GSA_family/contribution3")
UC_ROOT = C2 / "experiments" / "universal_converger" / "gsa_vln"
GATE1 = C2 / "experiments" / "gate1"
DUET_STYLE = C2 / "experiments" / "duet_style"
DUET_STYLE_ZS = C2 / "experiments" / "duet_style_zs"
BASELINES = C2 / "experiments" / "baselines"
ANNO_USER = C2 / "gr_duet_src" / "datasets" / "R2R" / "annotations" / "ESA_Dataset" / "Validation" / "Residential" / "User"

USERS = ["child", "keith", "moira", "rachel", "sheldon"]
PREFIX = "normalize navigation instruction to canonical navigation style: "
OFFICIAL_CKPT = C2 / "official_ckpt" / "gsa_r2r_grduet_finetuned.pt"

DIR_TOKENS = set("left right straight around forward backward up down upstairs downstairs".split())
ORD_TOKENS = set("first second third fourth fifth sixth seventh eighth ninth tenth".split())


def ensure_dirs() -> None:
    for name in ["data", "models", "rewrites", "raw", "logs", "reports", "candidates"]:
        (UC_ROOT / name).mkdir(parents=True, exist_ok=True)


def read_json(path: os.PathLike | str):
    with open(path) as f:
        return json.load(f)


def write_json(obj, path: os.PathLike | str, indent: int | None = 2) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=indent)
        f.write("\n")


def raw_pair_file(user: str) -> Path:
    return GATE1 / f"Residential_{user}_raw_600.json"


def canon_pair_file(user: str) -> Path:
    return GATE1 / f"Residential_{user}_canon_600.json"


def styled_baseline_dir(user: str) -> Path:
    return DUET_STYLE / f"per_ep_canon_{user}_raw"


def zero_shot_dir(user: str) -> Path:
    return DUET_STYLE_ZS / f"per_ep_canon_{user}_generic_zs"


def success_file(path: os.PathLike | str) -> Path:
    path = Path(path)
    if path.is_dir():
        cands = sorted(path.glob("Validation_*.json")) or sorted(path.glob("*.json"))
        if not cands:
            raise FileNotFoundError(f"no json result found under {path}")
        return cands[0]
    return path


def load_success(path: os.PathLike | str) -> Dict[str, int]:
    obj = read_json(success_file(path))
    if isinstance(obj, dict) and isinstance(obj.get("success"), dict):
        return {str(k): int(v) for k, v in obj["success"].items()}
    if isinstance(obj, dict) and len(obj) == 1:
        inner = next(iter(obj.values()))
        if isinstance(inner, dict) and isinstance(inner.get("per_ep_success"), dict):
            return {str(k): int(v) for k, v in inner["per_ep_success"].items()}
    if isinstance(obj, dict):
        return {str(k): int(v) for k, v in obj.items()}
    raise ValueError(f"unsupported success schema in {path}")


def load_user_instruction_map(user: str) -> Dict[str, str]:
    data = read_json(ANNO_USER / f"{user}.json")
    return {
        f"{item['path_id']}_{j}": instr
        for item in data
        for j, instr in enumerate(item["instructions"])
    }


def heldout_ids(user: str) -> List[str]:
    """Return the exact 600 ids used by the styled baseline arm."""
    ids = sorted(load_success(styled_baseline_dir(user)))
    if len(ids) != 600:
        raise ValueError(f"{user}: expected 600 styled-baseline ids, got {len(ids)}")
    return ids


def heldout_raw_text(user: str) -> Dict[str, str]:
    id2text = load_user_instruction_map(user)
    ids = heldout_ids(user)
    missing = [i for i in ids if i not in id2text]
    if missing:
        raise KeyError(f"{user}: {len(missing)} held-out ids missing annotation text; first={missing[:3]}")
    return {i: id2text[i] for i in ids}


def paired_examples(users: Sequence[str]) -> List[Tuple[str, str, str, str]]:
    """Return (user, episode_id, styled, canonical) true paired examples."""
    rows: List[Tuple[str, str, str, str]] = []
    for user in users:
        raw = read_json(raw_pair_file(user))
        canon = read_json(canon_pair_file(user))
        shared = sorted(set(raw) & set(canon))
        if len(shared) != 600:
            raise ValueError(f"{user}: expected 600 paired examples, got {len(shared)}")
        rows.extend((user, eid, raw[eid], canon[eid]) for eid in shared)
    return rows


def write_jsonl(rows: Iterable[dict], path: os.PathLike | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z]+", text.lower())


def token_count(text: str, vocab: set[str]) -> int:
    toks = tokenize(text)
    return sum(toks.count(w) for w in vocab)


def changed_ratio(raw_text: Dict[str, str], arm_text: Dict[str, str], ids: Sequence[str]) -> float:
    total = same = 0
    for eid in ids:
        if eid not in raw_text or eid not in arm_text:
            continue
        total += 1
        if raw_text[eid].strip().lower() == arm_text[eid].strip().lower():
            same += 1
    return 0.0 if total == 0 else 100.0 * (total - same) / total


def drop_rates(raw_text: Dict[str, str], arm_text: Dict[str, str], ids: Sequence[str]) -> Tuple[float, float]:
    checked = dir_drop = ord_drop = 0
    for eid in ids:
        if eid not in raw_text or eid not in arm_text:
            continue
        checked += 1
        if token_count(arm_text[eid], DIR_TOKENS) < token_count(raw_text[eid], DIR_TOKENS):
            dir_drop += 1
        if token_count(arm_text[eid], ORD_TOKENS) < token_count(raw_text[eid], ORD_TOKENS):
            ord_drop += 1
    if checked == 0:
        return 0.0, 0.0
    return 100.0 * dir_drop / checked, 100.0 * ord_drop / checked


def paired_stats(norew_path: os.PathLike | str, arm_path: os.PathLike | str) -> dict:
    raw_s = load_success(norew_path)
    arm_s = load_success(arm_path)
    ids = sorted(set(raw_s) & set(arm_s))
    if not ids:
        raise ValueError(f"0 shared ids between {norew_path} and {arm_path}")
    n = len(ids)
    sr_raw = 100.0 * sum(raw_s[i] for i in ids) / n
    sr_arm = 100.0 * sum(arm_s[i] for i in ids) / n
    fixed = sum(1 for i in ids if arm_s[i] == 1 and raw_s[i] == 0)
    broke = sum(1 for i in ids if arm_s[i] == 0 and raw_s[i] == 1)
    discordant = fixed + broke
    chi2 = (abs(fixed - broke) - 1) ** 2 / discordant if discordant else 0.0
    p = math.erfc(math.sqrt(chi2 / 2)) if discordant else 1.0
    return {
        "n": n,
        "styled_sr": sr_raw,
        "arm_sr": sr_arm,
        "delta": sr_arm - sr_raw,
        "fixed": fixed,
        "broke": broke,
        "mcnemar_p": p,
        "ids": ids,
    }


def arm_per_ep_dir(tag: str) -> Path:
    return UC_ROOT / f"per_ep_canon_{tag}"


def arm_rewrite_file(tag: str) -> Path:
    return UC_ROOT / "rewrites" / f"{tag}.json"


def arm_model_dir(tag: str) -> Path:
    return UC_ROOT / "models" / tag


def existing_validation_dir(path: os.PathLike | str) -> bool:
    path = Path(path)
    return path.exists() and bool(list(path.glob("Validation_*.json")) or list(path.glob("*.json")))


def glob_tags(pattern: str) -> List[str]:
    tags = []
    for path in sorted((UC_ROOT / "rewrites").glob(pattern)):
        tags.append(path.stem)
    return tags

