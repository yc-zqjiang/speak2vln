#!/usr/bin/env python3
"""Summarize Uni-NaVid raw/styled/SCFE bridge evaluation chunks."""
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
        return sorted(glob.glob(os.path.join(root, "**", "{}_*-*.json".format(split)), recursive=True))
    files = []
    for idx in range(total_chunks):
        pattern = os.path.join(root, "**", "{}_{}-{}.json".format(split, total_chunks, idx))
        matches = sorted(glob.glob(pattern, recursive=True))
        if len(matches) != 1:
            raise FileNotFoundError(
                "expected one chunk for {}_{}-{}.json under {}, found {}".format(
                    split, total_chunks, idx, root, len(matches)
                )
            )
        files.append(matches[0])
    return files


def load_arm(root: str, split: str, total_chunks: Optional[int]) -> Tuple[Dict[str, Dict], List[str]]:
    episodes: Dict[str, Dict] = {}
    files = find_chunk_files(root, split, total_chunks)
    if not files:
        raise FileNotFoundError("no Uni-NaVid eval chunk JSONs under {}".format(root))
    for path in files:
        chunk_key = os.path.splitext(os.path.basename(path))[0]
        with open(path) as f:
            chunk = json.load(f)
        for idx, (ep_id, metrics) in enumerate(chunk.items()):
            key = "{}:{:06d}".format(chunk_key, idx)
            item = dict(metrics)
            item.setdefault("episode_id", str(ep_id))
            item.setdefault("source_chunk", chunk_key)
            item.setdefault("chunk_ordinal", idx)
            episodes[key] = item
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
    return "n={} fixed={} broke={} chi2={:.2f} p={:.4g}".format(len(ids), fixed, broke, chi2, p)


def print_sources(name: str, files: Iterable[str], episodes: Dict[str, Dict]) -> None:
    files = list(files)
    print("  {:7s} episodes={} chunks={}".format(name, len(episodes), len(files)))
    for path in files:
        print("    {}".format(path))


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

    print("Uni-NaVid summary")
    for name in ("raw", "styled", "scfe"):
        print_sources(name, sources[name], arms[name])

    common_all = set(arms["raw"]) & set(arms["styled"]) & set(arms["scfe"])
    print("\ncommon episodes across all arms: {}".format(len(common_all)))
    print("\nmetric             raw      styled   scfe     styled-raw  scfe-styled  scfe-raw")
    for metric in args.metrics:
        vals = {name: mean_metric(arms[name], metric) for name in arms}
        if any(value is None for value in vals.values()):
            continue
        raw, styled, scfe = vals["raw"], vals["styled"], vals["scfe"]
        print(
            "{:17s} {:8.4f} {:8.4f} {:8.4f} {:+11.4f} {:+12.4f} {:+9.4f}".format(
                metric, raw, styled, scfe, styled - raw, scfe - styled, scfe - raw
            )
        )

    print("\npaired success raw->styled:  {}".format(paired_success(arms["raw"], arms["styled"])))
    print("paired success styled->scfe: {}".format(paired_success(arms["styled"], arms["scfe"])))
    print("paired success raw->scfe:    {}".format(paired_success(arms["raw"], arms["scfe"])))


if __name__ == "__main__":
    main()
