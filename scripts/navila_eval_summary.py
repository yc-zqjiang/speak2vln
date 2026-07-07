#!/usr/bin/env python3
"""Summarize NaVILA raw/styled/SCFE evaluation chunks.

Official NaVILA writes per-chunk JSON files containing per-episode metrics:
`eval_out/<ckpt>/VLN-CE-v1/<split>/<split>_<N>-<k>.json`.
This script aggregates the chunks and reports paired McNemar tests.
"""
import argparse
import glob
import json
import math
import os
from typing import Dict, Iterable, List, Optional, Tuple


METRIC_KEYS = {
    "success": ("success",),
    "spl": ("spl",),
    "ndtw": ("ndtw",),
    "distance_to_goal": ("distance_to_goal",),
    "path_length": ("path_length",),
    "oracle_success": ("oracle_success",),
    "steps_taken": ("steps_taken",),
}


def is_number(value) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def find_chunk_files(root: str, split: str, total_chunks: Optional[int]) -> List[str]:
    if os.path.isfile(root):
        return [root]

    if total_chunks is None:
        pattern = os.path.join(root, "**", f"{split}_*-*.json")
        return sorted(glob.glob(pattern, recursive=True))

    files = []
    for idx in range(total_chunks):
        pattern = os.path.join(root, "**", f"{split}_{total_chunks}-{idx}.json")
        matches = sorted(glob.glob(pattern, recursive=True))
        if len(matches) != 1:
            raise FileNotFoundError(f"expected one chunk for {split}_{total_chunks}-{idx}.json under {root}, found {len(matches)}")
        files.append(matches[0])
    return files


def load_arm(root: str, split: str, total_chunks: Optional[int]) -> Tuple[Dict[str, Dict], List[str]]:
    episodes: Dict[str, Dict] = {}
    files = find_chunk_files(root, split, total_chunks)
    if not files:
        raise FileNotFoundError(f"no NaVILA eval chunk JSONs under {root}")

    for path in files:
        with open(path) as f:
            chunk = json.load(f)
        for ep_id, metrics in chunk.items():
            episodes[str(ep_id)] = metrics
    return episodes, files


def mean_metric(episodes: Dict[str, Dict], metric: str) -> Optional[float]:
    keys = METRIC_KEYS.get(metric, (metric,))
    vals = []
    for data in episodes.values():
        for key in keys:
            if key in data and is_number(data[key]):
                vals.append(float(data[key]))
                break
    if not vals:
        return None
    return sum(vals) / len(vals)


def paired_success(before: Dict[str, Dict], after: Dict[str, Dict]) -> str:
    ids = sorted(set(before) & set(after))
    fixed = broke = 0
    for ep_id in ids:
        b = float(before[ep_id].get("success", 0.0)) >= 0.5
        a = float(after[ep_id].get("success", 0.0)) >= 0.5
        fixed += int((not b) and a)
        broke += int(b and (not a))
    discordant = fixed + broke
    if discordant:
        chi2 = (abs(fixed - broke) - 1) ** 2 / discordant
        p = math.erfc(math.sqrt(chi2 / 2))
    else:
        chi2 = 0.0
        p = 1.0
    return f"n={len(ids)} fixed={fixed} broke={broke} chi2={chi2:.2f} p={p:.4g}"


def print_sources(name: str, files: Iterable[str], episodes: Dict[str, Dict]) -> None:
    files = list(files)
    print(f"  {name:7s} episodes={len(episodes)} chunks={len(files)}")
    for path in files:
        print(f"    {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True)
    parser.add_argument("--styled", required=True)
    parser.add_argument("--scfe", required=True)
    parser.add_argument("--split", default="val_unseen")
    parser.add_argument("--total-chunks", type=int, default=None)
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=["success", "spl", "ndtw", "distance_to_goal", "oracle_success"],
    )
    args = parser.parse_args()

    arms = {}
    sources = {}
    for name, root in (("raw", args.raw), ("styled", args.styled), ("scfe", args.scfe)):
        arms[name], sources[name] = load_arm(root, args.split, args.total_chunks)

    print("NaVILA summary")
    for name in ("raw", "styled", "scfe"):
        print_sources(name, sources[name], arms[name])

    common_all = set(arms["raw"]) & set(arms["styled"]) & set(arms["scfe"])
    print(f"\ncommon episodes across all arms: {len(common_all)}")
    print("\nmetric             raw      styled   scfe     styled-raw  scfe-styled  scfe-raw")
    for metric in args.metrics:
        vals = {name: mean_metric(arms[name], metric) for name in arms}
        if any(value is None for value in vals.values()):
            continue
        raw, styled, scfe = vals["raw"], vals["styled"], vals["scfe"]
        print(
            f"{metric:17s} {raw:8.4f} {styled:8.4f} {scfe:8.4f}"
            f" {styled - raw:+11.4f} {scfe - styled:+12.4f} {scfe - raw:+9.4f}"
        )

    print(f"\npaired success raw->styled:  {paired_success(arms['raw'], arms['styled'])}")
    print(f"paired success styled->scfe: {paired_success(arms['styled'], arms['scfe'])}")
    print(f"paired success raw->scfe:    {paired_success(arms['raw'], arms['scfe'])}")


if __name__ == "__main__":
    main()
