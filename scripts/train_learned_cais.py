#!/usr/bin/env python3
"""Train a lightweight counterfactual risk model for learned CAIS.

The trainer consumes only explicitly supplied, non-val_unseen, multi-interface
per-episode results.  It builds labels relative to the original interface:

  fix     original failed, candidate interface succeeded
  break   original succeeded, candidate interface failed
  neutral all other cases
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import joblib
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer

from learned_cais_features import (
    SEMANTIC_NAMES,
    candidate_feature_rows,
    feature_schema,
    guard_not_val_unseen,
    load_candidate_records,
    load_manifest,
    resolve_candidate_json,
    semantic_interface_name,
)


VALID_LABELS = ["break", "fix", "neutral"]
METRIC_KEYS = {
    "success": ("success", "SUCCESS", "sr", "SR"),
}


def select_structured_features(rows: Sequence[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    return [row["features"] for row in rows]


def select_tfidf_text(rows: Sequence[Mapping[str, Any]]) -> List[str]:
    return [str(row.get("tfidf_text", "")) for row in rows]


def read_json(path: Path) -> Any:
    with path.open() as f:
        return json.load(f)


def metric_value(data: Mapping[str, Any], metric: str = "success") -> Optional[float]:
    for key in METRIC_KEYS.get(metric, (metric,)):
        value = data.get(key)
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            return float(value)
    return None


def success_bool(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value) >= 0.5
    return None


def parse_result_spec(value: str) -> Tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("--result must be semantic_name=/path")
    name, path = value.split("=", 1)
    name = name.strip()
    path = path.strip()
    if not name or not path:
        raise argparse.ArgumentTypeError("--result must be semantic_name=/path")
    semantic = semantic_interface_name(label=name, arm=name)
    if semantic not in SEMANTIC_NAMES:
        semantic = semantic_interface_name(label=name)
    return semantic, Path(path)


def find_stats_file(root: Path, split: str) -> Optional[Path]:
    if root.is_file():
        try:
            obj = read_json(root)
        except Exception:
            return None
        if isinstance(obj, dict) and ("_episodes" in obj or any(k in obj for k in ("success", "SUCCESS", "spl", "SPL"))):
            return root
        return None
    exact = sorted(root.glob(f"stats_ckpt_*_{split}.json"))
    if exact:
        return exact[-1]
    cands = sorted(root.glob("stats_ckpt_*_*.json"))
    return cands[-1] if cands else None


def extract_success_from_object(obj: Any, *, source: Path) -> Optional[Dict[str, int]]:
    if not isinstance(obj, dict):
        return None
    if isinstance(obj.get("success"), dict):
        out = {}
        for k, v in obj["success"].items():
            ok = success_bool(v)
            if ok is not None:
                out[str(k)] = int(ok)
        return out
    episodes = obj.get("_episodes")
    if isinstance(episodes, dict):
        out = {}
        for k, metrics in episodes.items():
            if not isinstance(metrics, dict):
                continue
            ok = success_bool(metric_value(metrics, "success"))
            if ok is not None:
                out[str(k)] = int(ok)
        return out
    if len(obj) == 1:
        inner = next(iter(obj.values()))
        if isinstance(inner, dict) and isinstance(inner.get("per_ep_success"), dict):
            out = {}
            for k, v in inner["per_ep_success"].items():
                ok = success_bool(v)
                if ok is not None:
                    out[str(k)] = int(ok)
            return out
    if all(isinstance(v, dict) for v in obj.values()):
        out = {}
        for k, metrics in obj.items():
            ok = success_bool(metric_value(metrics, "success")) if isinstance(metrics, dict) else None
            if ok is not None:
                out[str(k)] = int(ok)
        return out
    return None


def find_bridge_chunks(root: Path, split: str, total_chunks: Optional[int]) -> List[Path]:
    if root.is_file():
        return [root]
    if total_chunks is not None:
        files: List[Path] = []
        for idx in range(total_chunks):
            matches = sorted(root.glob(f"**/{split}_{total_chunks}-{idx}.json"))
            if len(matches) != 1:
                raise FileNotFoundError(
                    f"expected one {split}_{total_chunks}-{idx}.json under {root}, found {len(matches)}"
                )
            files.append(matches[0])
        return files
    exact = sorted(root.glob(f"**/{split}.json"))
    chunked = sorted(root.glob(f"**/{split}_*-*.json"))
    return exact + chunked


def load_success(path: Path, *, split: str, total_chunks: Optional[int], mode: str, allow_val_unseen: bool) -> Dict[str, int]:
    guard_not_val_unseen(path, allow=allow_val_unseen, purpose="training result labels")
    guard_not_val_unseen(split, allow=allow_val_unseen, purpose="training split")

    # IR2R-style eval output directory.
    if path.is_dir():
        for rel in (
            "logs/ir2r_results_best_ir2r.json",
            "logs/best_valid_best_Test_Residential_Basic_memory_train_50_True_memory.json",
        ):
            candidate = path / rel
            if candidate.exists():
                obj = read_json(candidate)
                extracted = extract_success_from_object(obj, source=candidate)
                if extracted:
                    return extracted

    if mode in {"auto", "official"}:
        stats = find_stats_file(path, split)
        if stats is not None:
            guard_not_val_unseen(stats, allow=allow_val_unseen, purpose="training result labels")
            obj = read_json(stats)
            extracted = extract_success_from_object(obj, source=stats)
            if extracted:
                return extracted
            if mode == "official":
                raise SystemExit(f"official result has no per-episode success: {stats}")

    if mode in {"auto", "bridge", "generic"}:
        chunks = find_bridge_chunks(path, split, total_chunks)
        merged: Dict[str, int] = {}
        for chunk in chunks:
            guard_not_val_unseen(chunk, allow=allow_val_unseen, purpose="training result labels")
            obj = read_json(chunk)
            extracted = extract_success_from_object(obj, source=chunk)
            if not extracted:
                continue
            for episode_id, ok in extracted.items():
                if episode_id in merged:
                    raise SystemExit(f"duplicate episode id {episode_id} while reading {path}")
                merged[episode_id] = int(ok)
        if merged:
            return merged

    raise SystemExit(f"could not load per-episode success labels from {path}")


def prepare_output_dir(path: Path, overwrite: bool) -> None:
    if path.exists() and any(path.iterdir()) and not overwrite:
        raise SystemExit(f"output directory is not empty: {path}. Use a new directory or --overwrite.")
    path.mkdir(parents=True, exist_ok=True)


def label_for(original_ok: int, candidate_ok: int) -> str:
    base = bool(original_ok)
    cand = bool(candidate_ok)
    if (not base) and cand:
        return "fix"
    if base and (not cand):
        return "break"
    return "neutral"


def build_training_examples(
    rows: Sequence[Mapping[str, Any]],
    success_by_semantic: Mapping[str, Mapping[str, int]],
    *,
    include_original_rows: bool,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    if "original" not in success_by_semantic:
        raise SystemExit("training requires a result for original=/path")
    original = success_by_semantic["original"]
    examples: List[Dict[str, Any]] = []
    missing = Counter()
    by_semantic = Counter()
    for row in rows:
        semantic = str(row["interface_semantic"])
        if semantic == "original" and not include_original_rows:
            continue
        if semantic not in success_by_semantic:
            missing[f"no_result:{semantic}"] += 1
            continue
        episode_id = str(row["episode_id"])
        if episode_id not in original:
            missing["missing_original_episode"] += 1
            continue
        if episode_id not in success_by_semantic[semantic]:
            missing[f"missing_episode:{semantic}"] += 1
            continue
        label = label_for(original[episode_id], success_by_semantic[semantic][episode_id])
        item = dict(row)
        item["label"] = label
        item["original_success"] = int(original[episode_id])
        item["candidate_success"] = int(success_by_semantic[semantic][episode_id])
        examples.append(item)
        by_semantic[semantic] += 1
    diagnostics = {
        "missing": dict(missing),
        "rows_by_semantic": dict(by_semantic),
        "labels": dict(Counter(ex["label"] for ex in examples)),
    }
    return examples, diagnostics


def build_pipeline(max_tfidf_features: int, random_state: int, classes: Sequence[str]) -> Pipeline:
    transformers: List[Tuple[str, Any]] = [
        (
            "structured",
            Pipeline(
                [
                    ("select", FunctionTransformer(select_structured_features, validate=False)),
                    ("dict", DictVectorizer(sparse=True)),
                ]
            ),
        )
    ]
    if max_tfidf_features > 0:
        transformers.append(
            (
                "tfidf",
                Pipeline(
                    [
                        ("select", FunctionTransformer(select_tfidf_text, validate=False)),
                        (
                            "tfidf",
                            TfidfVectorizer(
                                lowercase=True,
                                ngram_range=(1, 2),
                                min_df=1,
                                max_features=max_tfidf_features,
                            ),
                        ),
                    ]
                ),
            )
        )
    if len(set(classes)) < 2:
        classifier = DummyClassifier(strategy="most_frequent")
    else:
        classifier = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            solver="liblinear",
            random_state=random_state,
        )
    return Pipeline([("features", FeatureUnion(transformers)), ("classifier", classifier)])


def maybe_holdout_report(
    examples: Sequence[Mapping[str, Any]],
    *,
    dev_fraction: float,
    max_tfidf_features: int,
    random_state: int,
) -> Dict[str, Any]:
    y = [str(ex["label"]) for ex in examples]
    counts = Counter(y)
    report: Dict[str, Any] = {"enabled": False, "reason": ""}
    if dev_fraction <= 0:
        report["reason"] = "dev_fraction <= 0"
        return report
    if len(examples) < 10:
        report["reason"] = "too few examples for holdout"
        return report
    if len(counts) < 2 or min(counts.values()) < 2:
        report["reason"] = "need at least two labels with at least two examples each"
        return report
    idx = list(range(len(examples)))
    train_idx, dev_idx = train_test_split(
        idx,
        test_size=dev_fraction,
        random_state=random_state,
        stratify=y,
    )
    train_rows = [examples[i] for i in train_idx]
    dev_rows = [examples[i] for i in dev_idx]
    train_y = [str(ex["label"]) for ex in train_rows]
    dev_y = [str(ex["label"]) for ex in dev_rows]
    pipe = build_pipeline(max_tfidf_features, random_state, train_y)
    pipe.fit(train_rows, train_y)
    pred = list(pipe.predict(dev_rows))
    labels = [label for label in VALID_LABELS if label in set(dev_y) | set(pred)]
    report.update(
        {
            "enabled": True,
            "n_train": len(train_rows),
            "n_dev": len(dev_rows),
            "classification_report": classification_report(dev_y, pred, labels=labels, output_dict=True, zero_division=0),
            "confusion_matrix_labels": labels,
            "confusion_matrix": confusion_matrix(dev_y, pred, labels=labels).tolist(),
        }
    )
    return report


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(obj, f, indent=2, sort_keys=True)


def write_training_jsonl(path: Path, examples: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for ex in examples:
            compact = {
                "episode_id": ex["episode_id"],
                "agent_id": ex["agent_id"],
                "interface_semantic": ex["interface_semantic"],
                "interface_label": ex["interface_label"],
                "label": ex["label"],
                "original_success": ex["original_success"],
                "candidate_success": ex["candidate_success"],
                "features": ex["features"],
            }
            f.write(json.dumps(compact, sort_keys=True) + "\n")


def write_markdown_report(path: Path, report: Mapping[str, Any]) -> None:
    lines = [
        "# Learned CAIS Training Report",
        "",
        "Protocol: trained from explicitly supplied non-val_unseen per-episode labels.",
        "No val_unseen success, fixed/broke, or summary signal is consumed by this script unless --allow-val-unseen is passed.",
        "",
        "## Inputs",
        "",
        f"- Agent: `{report['agent_id']}`",
        f"- Candidate portfolio: `{report['candidate_json']}`",
        f"- Split: `{report['split']}`",
        "",
        "## Label Counts",
        "",
    ]
    for label, n in sorted(report["label_counts"].items()):
        lines.append(f"- `{label}`: {n}")
    lines += ["", "## Interface Rows", ""]
    for semantic, n in sorted(report["rows_by_semantic"].items()):
        lines.append(f"- `{semantic}`: {n}")
    if report.get("missing"):
        lines += ["", "## Missing Inputs", ""]
        for key, n in sorted(report["missing"].items()):
            lines.append(f"- `{key}`: {n}")
    holdout = report.get("holdout", {})
    lines += ["", "## Holdout", ""]
    if holdout.get("enabled"):
        lines.append(f"- train rows: {holdout['n_train']}")
        lines.append(f"- dev rows: {holdout['n_dev']}")
        acc = holdout.get("classification_report", {}).get("accuracy")
        if isinstance(acc, (int, float)):
            lines.append(f"- accuracy: {acc:.4f}")
    else:
        lines.append(f"- skipped: {holdout.get('reason', 'not requested')}")
    lines += [
        "",
        "## Frozen Routing Defaults",
        "",
        f"- lambda_break: {report['routing']['lambda_break']}",
        f"- gamma_cost: {report['routing']['gamma_cost']}",
        f"- margin: {report['routing']['margin']}",
        "",
    ]
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--candidate-json", type=Path, default=None)
    parser.add_argument("--agent-id", required=True)
    parser.add_argument("--result", action="append", type=parse_result_spec, default=[], help="semantic_name=/path")
    parser.add_argument("--split", default="dev", help="training split name; val_unseen is refused by default")
    parser.add_argument("--total-chunks", type=int, default=None)
    parser.add_argument("--mode", choices=["auto", "official", "bridge", "generic"], default="auto")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--include-original-rows", action="store_true")
    parser.add_argument("--max-tfidf-features", type=int, default=5000)
    parser.add_argument("--dev-fraction", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=13)
    parser.add_argument("--lambda-break", type=float, default=2.0)
    parser.add_argument("--gamma-cost", type=float, default=0.05)
    parser.add_argument("--margin", type=float, default=0.05)
    parser.add_argument("--allow-val-unseen", action="store_true")
    args = parser.parse_args()

    guard_not_val_unseen(args.split, allow=args.allow_val_unseen, purpose="training split")
    prepare_output_dir(args.output_dir, args.overwrite)
    manifest = load_manifest(args.manifest, allow_val_unseen=args.allow_val_unseen)
    candidate_path = resolve_candidate_json(manifest, args.candidate_json)
    records = load_candidate_records(candidate_path, allow_val_unseen=args.allow_val_unseen)

    if not args.result:
        raise SystemExit("provide at least original=/path and one enhanced --result")
    success_by_semantic: Dict[str, Dict[str, int]] = {}
    result_inputs: Dict[str, str] = {}
    for semantic, path in args.result:
        if semantic in success_by_semantic:
            raise SystemExit(f"duplicate result for semantic interface: {semantic}")
        success = load_success(path, split=args.split, total_chunks=args.total_chunks, mode=args.mode, allow_val_unseen=args.allow_val_unseen)
        success_by_semantic[semantic] = success
        result_inputs[semantic] = str(path)

    rows = candidate_feature_rows(records, agent_id=args.agent_id, manifest=manifest)
    examples, diagnostics = build_training_examples(rows, success_by_semantic, include_original_rows=args.include_original_rows)
    if not examples:
        write_json(
            args.output_dir / "training_report.json",
            {
                "agent_id": args.agent_id,
                "candidate_json": str(candidate_path),
                "split": args.split,
                "result_inputs": result_inputs,
                "missing": diagnostics["missing"],
                "error": "no training examples",
            },
        )
        raise SystemExit("no training examples could be built; see training_report.json")

    y = [str(ex["label"]) for ex in examples]
    holdout = maybe_holdout_report(
        examples,
        dev_fraction=args.dev_fraction,
        max_tfidf_features=args.max_tfidf_features,
        random_state=args.random_state,
    )
    pipeline = build_pipeline(args.max_tfidf_features, args.random_state, y)
    pipeline.fit(examples, y)
    classifier = pipeline.named_steps["classifier"]
    classes = list(getattr(classifier, "classes_", sorted(set(y))))

    artifact = {
        "pipeline": pipeline,
        "classes": classes,
        "agent_id": args.agent_id,
        "feature_schema": feature_schema(),
        "routing": {
            "lambda_break": args.lambda_break,
            "gamma_cost": args.gamma_cost,
            "margin": args.margin,
        },
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "non-val_unseen only unless explicitly overridden before freezing",
    }
    model_path = args.output_dir / "model.joblib"
    joblib.dump(artifact, model_path)
    write_json(args.output_dir / "feature_schema.json", feature_schema())
    write_training_jsonl(args.output_dir / "training_examples.jsonl", examples)

    report = {
        "agent_id": args.agent_id,
        "candidate_json": str(candidate_path),
        "manifest": str(args.manifest) if args.manifest else None,
        "split": args.split,
        "allow_val_unseen": bool(args.allow_val_unseen),
        "n_candidate_episodes": len(records),
        "n_feature_rows": len(rows),
        "n_training_examples": len(examples),
        "label_counts": dict(Counter(y)),
        "rows_by_semantic": diagnostics["rows_by_semantic"],
        "missing": diagnostics["missing"],
        "result_inputs": result_inputs,
        "result_coverage": {k: len(v) for k, v in success_by_semantic.items()},
        "model_path": str(model_path),
        "classes": classes,
        "holdout": holdout,
        "routing": artifact["routing"],
        "created_at_utc": artifact["trained_at_utc"],
    }
    write_json(args.output_dir / "training_report.json", report)
    write_markdown_report(args.output_dir / "training_report.md", report)

    print(f"wrote model: {model_path}")
    print(f"wrote report: {args.output_dir / 'training_report.json'}")
    print("labels: " + " ".join(f"{k}:{v}" for k, v in sorted(Counter(y).items())))
    if diagnostics["missing"]:
        print("missing: " + " ".join(f"{k}:{v}" for k, v in sorted(diagnostics["missing"].items())))


if __name__ == "__main__":
    main()
