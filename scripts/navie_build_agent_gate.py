#!/usr/bin/env python3
"""Build an agent-aware NavIE gate arm from existing candidate arms.

The default gate is intentionally conservative: use the rewritten instruction
only when c04 actually changes the text and the original instruction is not too
long. This reduces over-expansion risk while keeping the method deployable: at
test time it needs only the original text and deterministic candidate text.

If c00/c04 NaVILA result directories are provided, the script also writes an
offline report by mixing the already-evaluated per-episode metrics according to
the gate choices. That report is for fast triage; the generated text map should
still be evaluated as its own arm.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


METRIC_KEYS = {
    "success": ("success",),
    "spl": ("spl",),
    "ndtw": ("ndtw",),
    "distance_to_goal": ("distance_to_goal",),
    "oracle_success": ("oracle_success",),
}


def load_text(path: Path) -> Dict[str, str]:
    return {str(k): str(v) for k, v in json.load(open(path)).items()}


def word_count(text: str) -> int:
    return len(re.findall(r"[a-z]+", text.lower()))


def normalized(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().lower()


def changed(a: str, b: str) -> bool:
    return normalized(a) != normalized(b)


def gate_use_rewrite(original: str, rewrite: str, max_source_words: int) -> bool:
    return changed(original, rewrite) and word_count(original) <= max_source_words


def find_chunk_files(root: Path, split: str, total_chunks: Optional[int]) -> List[Path]:
    if root.is_file():
        return [root]
    if total_chunks is None:
        return [Path(p) for p in sorted(glob.glob(str(root / "**" / f"{split}_*-*.json"), recursive=True))]
    files: List[Path] = []
    for idx in range(total_chunks):
        matches = sorted(glob.glob(str(root / "**" / f"{split}_{total_chunks}-{idx}.json"), recursive=True))
        if len(matches) != 1:
            raise FileNotFoundError(
                f"expected one chunk for {split}_{total_chunks}-{idx}.json under {root}, found {len(matches)}"
            )
        files.append(Path(matches[0]))
    return files


def load_metrics(root: Optional[Path], split: str, total_chunks: Optional[int]) -> Dict[str, Dict]:
    if root is None:
        return {}
    episodes: Dict[str, Dict] = {}
    for path in find_chunk_files(root, split, total_chunks):
        chunk = json.load(open(path))
        for ep_id, metrics in chunk.items():
            if isinstance(metrics, dict):
                episodes[str(ep_id)] = metrics
    return episodes


def load_metric_chunks(root: Path, split: str, total_chunks: Optional[int]) -> List[Tuple[Path, Dict[str, Dict]]]:
    return [(path, json.load(open(path))) for path in find_chunk_files(root, split, total_chunks)]


def metric_value(metrics: Dict, metric: str) -> Optional[float]:
    for key in METRIC_KEYS.get(metric, (metric,)):
        value = metrics.get(key)
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            return float(value)
    return None


def mean_metric(episodes: Dict[str, Dict], ids: Iterable[str], metric: str) -> Optional[float]:
    values = []
    for ep_id in ids:
        value = metric_value(episodes[ep_id], metric)
        if value is not None:
            values.append(value)
    if not values:
        return None
    return sum(values) / len(values)


def paired_success(raw: Dict[str, Dict], arm: Dict[str, Dict], ids: Iterable[str]) -> Tuple[int, int, float]:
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
    if not discordant:
        return fixed, broke, 1.0
    chi2 = (abs(fixed - broke) - 1) ** 2 / discordant
    return fixed, broke, math.erfc(math.sqrt(chi2 / 2))


def fmt(value: Optional[float]) -> str:
    return "NA" if value is None else f"{value:.4f}"


def write_report(
    path: Path,
    out_text: Path,
    selection: Dict[str, bool],
    raw: Dict[str, Dict],
    rewrite: Dict[str, Dict],
    mixed: Dict[str, Dict],
    max_source_words: int,
) -> None:
    ids = sorted(set(raw) & set(rewrite) & set(mixed), key=lambda x: int(x) if x.isdigit() else x)
    metrics = ["success", "spl", "ndtw", "distance_to_goal", "oracle_success"]
    lines = [
        "# NavIE Agent-Aware Gate Report",
        "",
        f"Gate text map: `{out_text}`",
        f"Rule: use `c04` iff c04 changes the source and source word count <= `{max_source_words}`.",
        f"Selected rewrite episodes: {sum(selection.values())}/{len(selection)}",
        "",
        "| arm | n | success | spl | ndtw | distance_to_goal | oracle_success | fixed | broke | McNemar p |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, data in (("c00", raw), ("c04", rewrite), ("gate", mixed)):
        common = ids if name == "gate" else sorted(set(raw) & set(data), key=lambda x: int(x) if x.isdigit() else x)
        fixed, broke, p = paired_success(raw, data, common)
        lines.append(
            f"| {name} | {len(common)} | "
            + " | ".join(fmt(mean_metric(data, common, metric)) for metric in metrics)
            + f" | {fixed} | {broke} | {p:.4g} |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--c00-text", type=Path, required=True)
    parser.add_argument("--c04-text", type=Path, required=True)
    parser.add_argument("--out-text", type=Path, required=True)
    parser.add_argument("--selection-json", type=Path, default=None)
    parser.add_argument("--max-source-words", type=int, default=38)
    parser.add_argument("--raw-results", type=Path, default=None)
    parser.add_argument("--rewrite-results", type=Path, default=None)
    parser.add_argument("--mixed-results-dir", type=Path, default=None)
    parser.add_argument("--split", default="val_unseen")
    parser.add_argument("--total-chunks", type=int, default=None)
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()

    c00 = load_text(args.c00_text)
    c04 = load_text(args.c04_text)
    ids = sorted(set(c00) & set(c04), key=lambda x: int(x) if x.isdigit() else x)
    if not ids:
        raise SystemExit("no shared ids between c00 and c04 text maps")

    selected_text: Dict[str, str] = {}
    selection: Dict[str, bool] = {}
    for ep_id in ids:
        use_rewrite = gate_use_rewrite(c00[ep_id], c04[ep_id], args.max_source_words)
        selection[ep_id] = use_rewrite
        selected_text[ep_id] = c04[ep_id] if use_rewrite else c00[ep_id]

    args.out_text.parent.mkdir(parents=True, exist_ok=True)
    json.dump(selected_text, open(args.out_text, "w"), indent=2)
    print(f"wrote {args.out_text}: n={len(selected_text)} rewrites={sum(selection.values())}")

    if args.selection_json:
        args.selection_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            ep_id: {
                "use_rewrite": bool(selection[ep_id]),
                "source_words": word_count(c00[ep_id]),
                "changed": changed(c00[ep_id], c04[ep_id]),
            }
            for ep_id in ids
        }
        json.dump(payload, open(args.selection_json, "w"), indent=2)
        print(f"wrote {args.selection_json}")

    if args.raw_results and args.rewrite_results:
        raw = load_metrics(args.raw_results, args.split, args.total_chunks)
        rewrite = load_metrics(args.rewrite_results, args.split, args.total_chunks)
        common = sorted(set(raw) & set(rewrite) & set(selection), key=lambda x: int(x) if x.isdigit() else x)
        mixed = {ep_id: rewrite[ep_id] if selection[ep_id] else raw[ep_id] for ep_id in common}
        if args.mixed_results_dir:
            raw_chunks = load_metric_chunks(args.raw_results, args.split, args.total_chunks)
            args.mixed_results_dir.mkdir(parents=True, exist_ok=True)
            for path, chunk in raw_chunks:
                mixed_chunk = {}
                for ep_id in chunk:
                    ep_id = str(ep_id)
                    if ep_id in mixed:
                        mixed_chunk[ep_id] = mixed[ep_id]
                out_path = args.mixed_results_dir / path.name
                json.dump(mixed_chunk, open(out_path, "w"), indent=2)
                print(f"wrote {out_path}: n={len(mixed_chunk)}")
        report = args.report or args.out_text.with_suffix(".report.md")
        write_report(report, args.out_text, selection, raw, rewrite, mixed, args.max_source_words)
        print(f"wrote {report}")


if __name__ == "__main__":
    main()
