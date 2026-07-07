#!/usr/bin/env python3
"""Summarize VLN-CE raw/styled/SCFE evaluation JSONs.

Official VLN-CE eval writes aggregate metrics only. If you first run
`vlnce_patch_per_episode.py` on the VLN-CE repo, this script also reports paired
McNemar tests from the `_episodes` payload.
"""
import argparse
import glob
import json
import math
import os
from pathlib import Path
from typing import Dict, Optional


def resolve(path: str) -> str:
    if os.path.isdir(path):
        cands = sorted(glob.glob(os.path.join(path, "stats_ckpt_*_*.json")))
        if not cands:
            raise FileNotFoundError(f"no stats_ckpt json in {path}")
        return cands[-1]
    return path


def load(path: str) -> Dict:
    resolved = resolve(path)
    obj = json.load(open(resolved))
    obj["_path"] = resolved
    return obj


def metric(obj: Dict, name: str) -> Optional[float]:
    for key in (name, name.lower(), name.upper()):
        if key in obj and not key.startswith("_") and isinstance(obj[key], (int, float)):
            return float(obj[key])
    return None


def paired_success(raw: Dict, arm: Dict) -> Optional[str]:
    raw_eps = raw.get("_episodes")
    arm_eps = arm.get("_episodes")
    if not isinstance(raw_eps, dict) or not isinstance(arm_eps, dict):
        return None
    ids = sorted(set(raw_eps) & set(arm_eps))
    if not ids:
        return None
    fixed = broke = 0
    for key in ids:
        r = float(raw_eps[key].get("success", 0.0)) >= 0.5
        a = float(arm_eps[key].get("success", 0.0)) >= 0.5
        fixed += int((not r) and a)
        broke += int(r and (not a))
    discordant = fixed + broke
    if discordant:
        chi2 = (abs(fixed - broke) - 1) ** 2 / discordant
        p = math.erfc(math.sqrt(chi2 / 2))
    else:
        chi2 = 0.0
        p = 1.0
    return f"n={len(ids)} fixed={fixed} broke={broke} chi2={chi2:.2f} p={p:.4g}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True)
    parser.add_argument("--styled", required=True)
    parser.add_argument("--scfe", required=True)
    parser.add_argument("--metrics", nargs="+", default=["success", "spl", "ndtw"])
    args = parser.parse_args()

    arms = {
        "raw": load(args.raw),
        "styled": load(args.styled),
        "scfe": load(args.scfe),
    }
    print("VLN-CE summary")
    for name, obj in arms.items():
        print(f"  {name:7s} {obj['_path']}")

    print("\nmetric       raw      styled   scfe     styled-raw  scfe-styled  scfe-raw")
    for m in args.metrics:
        vals = {name: metric(obj, m) for name, obj in arms.items()}
        if any(v is None for v in vals.values()):
            continue
        raw, styled, scfe = vals["raw"], vals["styled"], vals["scfe"]
        print(
            f"{m:10s} {raw:8.4f} {styled:8.4f} {scfe:8.4f}"
            f" {styled - raw:+11.4f} {scfe - styled:+12.4f} {scfe - raw:+9.4f}"
        )

    for arm in ("styled", "scfe"):
        res = paired_success(arms["raw"], arms[arm])
        if res:
            print(f"\npaired success raw->{arm}: {res}")
    res = paired_success(arms["styled"], arms["scfe"])
    if res:
        print(f"paired success styled->scfe: {res}")


if __name__ == "__main__":
    main()
