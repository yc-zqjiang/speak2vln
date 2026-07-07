#!/usr/bin/env python3
"""Compare one raw VLN-family arm against arbitrary candidate arms.

Inputs can be either:
  - official VLN-CE result dirs/files containing stats_ckpt_* JSON files, or
  - NaVILA/Uni-NaVid bridge result dirs/files containing per-episode chunk JSONs.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


METRIC_KEYS = {
    "success": ("success", "SUCCESS"),
    "spl": ("spl", "SPL"),
    "ndtw": ("ndtw", "NDTW"),
    "distance_to_goal": ("distance_to_goal", "DISTANCE_TO_GOAL"),
    "path_length": ("path_length", "PATH_LENGTH"),
    "oracle_success": ("oracle_success", "ORACLE_SUCCESS"),
    "steps_taken": ("steps_taken", "STEPS_TAKEN"),
}


def is_number(value) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def parse_arm(value: str) -> Tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("--arm must be label=/path")
    label, path = value.split("=", 1)
    label = label.strip()
    path = path.strip()
    if not label or not path:
        raise argparse.ArgumentTypeError("--arm must be label=/path")
    return label, path


def find_stats_file(root: str) -> Optional[str]:
    if os.path.isfile(root):
        try:
            obj = json.load(open(root))
        except Exception:
            return None
        if any(key.startswith("stats_ckpt") for key in (Path(root).name,)) or "_episodes" in obj:
            return root
        if any(key in obj for key in ("success", "SUCCESS", "spl", "SPL", "ndtw", "NDTW")):
            return root
        return None
    cands = sorted(glob.glob(os.path.join(root, "stats_ckpt_*_*.json")))
    return cands[-1] if cands else None


def metric_value(data: Dict, metric: str) -> Optional[float]:
    for key in METRIC_KEYS.get(metric, (metric,)):
        value = data.get(key)
        if is_number(value):
            return float(value)
    return None


def load_official(path: str) -> Dict:
    resolved = find_stats_file(path)
    if resolved is None:
        raise FileNotFoundError(f"no official VLN-CE stats JSON found under {path}")
    obj = json.load(open(resolved))
    aggregate = {
        metric: value
        for metric in METRIC_KEYS
        for value in [metric_value(obj, metric)]
        if value is not None
    }
    episodes = obj.get("_episodes", {})
    if not isinstance(episodes, dict):
        episodes = {}
    return {
        "kind": "official",
        "path": path,
        "files": [resolved],
        "aggregate": aggregate,
        "episodes": {str(k): v for k, v in episodes.items() if isinstance(v, dict)},
    }


def find_chunk_files(root: str, split: str, total_chunks: Optional[int]) -> List[str]:
    if os.path.isfile(root):
        return [root]
    if total_chunks is None:
        return sorted(glob.glob(os.path.join(root, "**", f"{split}_*-*.json"), recursive=True))
    files: List[str] = []
    for idx in range(total_chunks):
        pattern = os.path.join(root, "**", f"{split}_{total_chunks}-{idx}.json")
        matches = sorted(glob.glob(pattern, recursive=True))
        if len(matches) != 1:
            raise FileNotFoundError(
                f"expected one chunk for {split}_{total_chunks}-{idx}.json under {root}, found {len(matches)}"
            )
        files.append(matches[0])
    return files


def add_episode(episodes: Dict[str, Dict], preferred_key: str, metrics: Dict, path: str, ordinal: int) -> None:
    key = str(preferred_key)
    if key in episodes:
        key = f"{Path(path).stem}:{ordinal:06d}"
        suffix = 1
        while key in episodes:
            key = f"{Path(path).stem}:{ordinal:06d}:{suffix}"
            suffix += 1
    item = dict(metrics)
    item.setdefault("episode_id", str(preferred_key))
    episodes[key] = item


def load_bridge(path: str, split: str, total_chunks: Optional[int]) -> Dict:
    files = find_chunk_files(path, split, total_chunks)
    if not files:
        raise FileNotFoundError(f"no bridge chunk JSONs under {path}")
    episodes: Dict[str, Dict] = {}
    for chunk_path in files:
        chunk = json.load(open(chunk_path))
        if not isinstance(chunk, dict):
            raise ValueError(f"bridge chunk must be a dict: {chunk_path}")
        for ordinal, (ep_id, metrics) in enumerate(chunk.items()):
            if isinstance(metrics, dict):
                add_episode(episodes, str(ep_id), metrics, chunk_path, ordinal)
    return {
        "kind": "bridge",
        "path": path,
        "files": files,
        "aggregate": {},
        "episodes": episodes,
    }


def load_result(path: str, split: str, total_chunks: Optional[int], mode: str) -> Dict:
    if mode == "official":
        return load_official(path)
    if mode == "bridge":
        return load_bridge(path, split, total_chunks)
    if find_stats_file(path):
        return load_official(path)
    return load_bridge(path, split, total_chunks)


def mean_metric(result: Dict, metric: str) -> Optional[float]:
    if metric in result["aggregate"]:
        return result["aggregate"][metric]
    vals = []
    for data in result["episodes"].values():
        value = metric_value(data, metric)
        if value is not None:
            vals.append(value)
    if not vals:
        return None
    return sum(vals) / len(vals)


def paired_success(raw: Dict[str, Dict], arm: Dict[str, Dict]) -> Optional[Tuple[int, int, int, float]]:
    ids = sorted(set(raw) & set(arm))
    if not ids:
        return None
    fixed = broke = 0
    for ep_id in ids:
        r = metric_value(raw[ep_id], "success")
        a = metric_value(arm[ep_id], "success")
        if r is None or a is None:
            continue
        r_ok = r >= 0.5
        a_ok = a >= 0.5
        fixed += int((not r_ok) and a_ok)
        broke += int(r_ok and (not a_ok))
    discordant = fixed + broke
    if discordant:
        chi2 = (abs(fixed - broke) - 1) ** 2 / discordant
        p = math.erfc(math.sqrt(chi2 / 2))
    else:
        p = 1.0
    return len(ids), fixed, broke, p


def fmt(value: Optional[float]) -> str:
    return "NA" if value is None else f"{value:.4f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True, help="raw result dir/file")
    parser.add_argument("--raw-name", default="raw")
    parser.add_argument("--arm", action="append", type=parse_arm, default=[], help="label=result_dir_or_file")
    parser.add_argument("--split", default="val_unseen")
    parser.add_argument("--total-chunks", type=int, default=None)
    parser.add_argument("--mode", choices=["auto", "official", "bridge"], default="auto")
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=["success", "spl", "ndtw", "distance_to_goal", "oracle_success"],
    )
    args = parser.parse_args()

    raw = load_result(args.raw, args.split, args.total_chunks, args.mode)
    arms = [(label, load_result(path, args.split, args.total_chunks, args.mode)) for label, path in args.arm]

    print("NavIE VLN-family summary")
    print(f"  {args.raw_name:16s} kind={raw['kind']} episodes={len(raw['episodes'])} files={len(raw['files'])}")
    for path in raw["files"]:
        print(f"    {path}")
    for label, result in arms:
        print(f"  {label:16s} kind={result['kind']} episodes={len(result['episodes'])} files={len(result['files'])}")
        for path in result["files"]:
            print(f"    {path}")

    print("\narm              n_common  " + "  ".join(f"{m:>10s}" for m in args.metrics) + "  success_delta  fixed  broke  p")
    raw_metrics = {metric: mean_metric(raw, metric) for metric in args.metrics}
    print(
        f"{args.raw_name:16s} {'-':>8s}  "
        + "  ".join(f"{fmt(raw_metrics[m]):>10s}" for m in args.metrics)
        + "  "
        + f"{'-':>13s} {'-':>6s} {'-':>6s} {'-':>8s}"
    )
    raw_success = raw_metrics.get("success")
    for label, result in arms:
        metrics = {metric: mean_metric(result, metric) for metric in args.metrics}
        pair = paired_success(raw["episodes"], result["episodes"])
        n_common, fixed, broke, p = pair if pair else (0, 0, 0, float("nan"))
        success = metrics.get("success")
        delta = None if raw_success is None or success is None else success - raw_success
        print(
            f"{label:16s} {n_common:8d}  "
            + "  ".join(f"{fmt(metrics[m]):>10s}" for m in args.metrics)
            + f"  {fmt(delta):>13s} {fixed:6d} {broke:6d} {p:8.4g}"
        )


if __name__ == "__main__":
    main()
