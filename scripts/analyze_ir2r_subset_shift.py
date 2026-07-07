#!/usr/bin/env python3
"""Paired subset analysis for IR2R custom text arms.

The IR2R evaluator reports metrics over all 2349 episodes even when a custom
arm replaces only a subset of instructions. This script restricts the paired
McNemar/SR analysis to the replaced ids in a text JSON.

Usage:
  TEXT=experiments/real_asr_shift/asr_phone40.json ARM=asr_phone40 \
    python scripts/analyze_ir2r_subset_shift.py
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path


C2 = Path("/home/kj/GSA_family/contribution2")
IR = C2 / "experiments/ir2r_user"
TEXT = Path(os.environ["TEXT"])
RAW_ARM = os.environ.get("RAW_ARM", "standard")
ARM = os.environ["ARM"]


def per_ep(arm: str):
    p = IR / "eval" / arm / "logs" / "ir2r_results_best_ir2r.json"
    d = json.load(open(p))
    return d[list(d)[0]]["per_ep_success"]


def mcnemar(b: int, c: int) -> float:
    disc = b + c
    if disc == 0:
        return 1.0
    chi2 = (abs(b - c) - 1) ** 2 / disc
    return math.erfc(math.sqrt(chi2 / 2))


def main() -> None:
    ids = set(json.load(open(TEXT)).keys())
    raw = per_ep(RAW_ARM)
    arm = per_ep(ARM)
    common = sorted(ids & raw.keys() & arm.keys())
    if not common:
        raise SystemExit("no common ids")
    raw_sr = 100 * sum(raw[i] for i in common) / len(common)
    arm_sr = 100 * sum(arm[i] for i in common) / len(common)
    b = sum(1 for i in common if raw[i] == 1 and arm[i] == 0)
    c = sum(1 for i in common if raw[i] == 0 and arm[i] == 1)
    print(f"subset ids from {TEXT}")
    print(f"raw={RAW_ARM} arm={ARM} n={len(common)}")
    print(f"SR raw={raw_sr:.2f} arm={arm_sr:.2f} delta={arm_sr-raw_sr:+.2f}")
    print(f"McNemar raw->arm: raw_success->arm_fail b={b}, raw_fail->arm_success c={c}, p={mcnemar(b,c):.4g}")


if __name__ == "__main__":
    main()
