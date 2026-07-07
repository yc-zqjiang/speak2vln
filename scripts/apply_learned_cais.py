#!/usr/bin/env python3
"""Apply a frozen learned CAIS model to a semantic interface portfolio.

By default this script refuses split/path/output names containing val_unseen.
Future formal use on val_unseen should happen only after the model, lambda,
gamma, margin, and features are frozen, with --allow-val-unseen recorded in the
audit trail.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import joblib

from learned_cais_features import (
    SEMANTIC_NAMES,
    candidate_feature_rows,
    guard_not_val_unseen,
    interface_cost,
    load_candidate_records,
    load_manifest,
    resolve_candidate_json,
)


def read_routing_value(artifact: Mapping[str, Any], key: str, override: Optional[float]) -> float:
    if override is not None:
        return float(override)
    routing = artifact.get("routing", {}) if isinstance(artifact, dict) else {}
    defaults = {"lambda_break": 2.0, "gamma_cost": 0.05, "margin": 0.05}
    return float(routing.get(key, defaults[key]))


def class_probability(classes: Sequence[str], probabilities: Sequence[float], target: str) -> float:
    for cls, prob in zip(classes, probabilities):
        if str(cls) == target:
            return float(prob)
    return 0.0


def predict_risk(artifact: Mapping[str, Any], row: Mapping[str, Any]) -> Dict[str, float]:
    pipeline = artifact["pipeline"]
    classifier = pipeline.named_steps.get("classifier")
    classes = list(getattr(classifier, "classes_", artifact.get("classes", [])))
    if hasattr(pipeline, "predict_proba"):
        proba = list(pipeline.predict_proba([row])[0])
    else:
        pred = str(pipeline.predict([row])[0])
        proba = [1.0 if str(cls) == pred else 0.0 for cls in classes]
    return {
        "p_fix": class_probability(classes, proba, "fix"),
        "p_break": class_probability(classes, proba, "break"),
        "p_neutral": class_probability(classes, proba, "neutral"),
    }


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(obj, f, indent=2, sort_keys=True)


def write_report(path: Path, report: Mapping[str, Any]) -> None:
    lines = [
        "# Learned CAIS Apply Report",
        "",
        f"- Agent: `{report['agent_id']}`",
        f"- Candidate portfolio: `{report['candidate_json']}`",
        f"- Output text map: `{report['output_text']}`",
        f"- Split label: `{report['split']}`",
        f"- lambda_break: {report['routing']['lambda_break']}",
        f"- gamma_cost: {report['routing']['gamma_cost']}",
        f"- margin: {report['routing']['margin']}",
        "",
        "## Selection Distribution",
        "",
    ]
    for semantic, n in sorted(report["selection_distribution"].items()):
        lines.append(f"- `{semantic}`: {n}")
    lines += ["", "## Score Summary", ""]
    lines.append(f"- selected enhanced rows: {report['selected_enhanced_count']}")
    lines.append(f"- kept original rows: {report['kept_original_count']}")
    lines.append(f"- max selected score: {report['score_summary']['max_selected_score']}")
    lines.append(f"- min selected score: {report['score_summary']['min_selected_score']}")
    lines.append("")
    path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--candidate-json", type=Path, default=None)
    parser.add_argument("--agent-id", default=None)
    parser.add_argument("--split", default="dev", help="application split label; val_unseen is refused by default")
    parser.add_argument("--output-text", type=Path, required=True)
    parser.add_argument("--debug-json", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--lambda-break", type=float, default=None)
    parser.add_argument("--gamma-cost", type=float, default=None)
    parser.add_argument("--margin", type=float, default=None)
    parser.add_argument("--length-cost-weight", type=float, default=0.25)
    parser.add_argument("--allow-val-unseen", action="store_true")
    args = parser.parse_args()

    guard_not_val_unseen(args.split, allow=args.allow_val_unseen, purpose="application split")
    guard_not_val_unseen(args.output_text, allow=args.allow_val_unseen, purpose="learned selector output")
    if args.debug_json:
        guard_not_val_unseen(args.debug_json, allow=args.allow_val_unseen, purpose="learned selector debug output")
    if args.report:
        guard_not_val_unseen(args.report, allow=args.allow_val_unseen, purpose="learned selector report output")

    artifact = joblib.load(args.model)
    agent_id = args.agent_id or str(artifact.get("agent_id", "unknown_agent"))
    manifest = load_manifest(args.manifest, allow_val_unseen=args.allow_val_unseen)
    candidate_path = resolve_candidate_json(manifest, args.candidate_json)
    records = load_candidate_records(candidate_path, allow_val_unseen=args.allow_val_unseen)
    rows = candidate_feature_rows(records, agent_id=agent_id, manifest=manifest)

    lambda_break = read_routing_value(artifact, "lambda_break", args.lambda_break)
    gamma_cost = read_routing_value(artifact, "gamma_cost", args.gamma_cost)
    margin = read_routing_value(artifact, "margin", args.margin)

    by_episode: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        by_episode[str(row["episode_id"])].append(row)

    selected_text: Dict[str, str] = {}
    debug: Dict[str, Any] = {}
    distribution = Counter()
    selected_scores: List[float] = []
    kept_original = 0
    selected_enhanced = 0
    for episode_id in sorted(by_episode):
        episode_rows = by_episode[episode_id]
        original_rows = [row for row in episode_rows if row["interface_semantic"] == "original"]
        original = original_rows[0] if original_rows else episode_rows[0]
        best_row: Optional[Mapping[str, Any]] = None
        best_eval: Optional[Dict[str, float]] = None
        all_scores: List[Dict[str, Any]] = []
        for row in episode_rows:
            semantic = str(row["interface_semantic"])
            if semantic == "original":
                all_scores.append(
                    {
                        "interface_semantic": semantic,
                        "score": 0.0,
                        "p_fix": 0.0,
                        "p_break": 0.0,
                        "p_neutral": 1.0,
                        "cost": 0.0,
                    }
                )
                continue
            risk = predict_risk(artifact, row)
            length_ratio = float(row["features"].get("candidate_source_word_ratio", 1.0))
            cost = interface_cost(semantic, length_ratio, args.length_cost_weight)
            score = risk["p_fix"] - lambda_break * risk["p_break"] - gamma_cost * cost
            scored = {
                "interface_semantic": semantic,
                "score": float(score),
                "p_fix": float(risk["p_fix"]),
                "p_break": float(risk["p_break"]),
                "p_neutral": float(risk["p_neutral"]),
                "cost": float(cost),
            }
            all_scores.append(scored)
            if best_eval is None or score > best_eval["score"]:
                best_row = row
                best_eval = scored
        if best_row is not None and best_eval is not None and best_eval["score"] >= margin:
            selected = best_row
            selected_eval = best_eval
            selected_enhanced += 1
        else:
            selected = original
            selected_eval = {
                "interface_semantic": "original",
                "score": 0.0,
                "p_fix": 0.0,
                "p_break": 0.0,
                "p_neutral": 1.0,
                "cost": 0.0,
            }
            kept_original += 1
        semantic = str(selected["interface_semantic"])
        selected_text[episode_id] = str(selected["candidate_text"])
        distribution[semantic] += 1
        selected_scores.append(float(selected_eval["score"]))
        debug[episode_id] = {
            "selected_interface": semantic,
            "selected_score": float(selected_eval["score"]),
            "scores": sorted(all_scores, key=lambda x: x["score"], reverse=True),
        }

    args.output_text.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output_text, selected_text)
    debug_path = args.debug_json or args.output_text.with_name(args.output_text.stem + "_debug.json")
    report_path = args.report or args.output_text.with_name(args.output_text.stem + "_report.md")
    write_json(debug_path, debug)
    score_summary = {
        "max_selected_score": round(max(selected_scores), 6) if selected_scores else None,
        "min_selected_score": round(min(selected_scores), 6) if selected_scores else None,
    }
    report = {
        "agent_id": agent_id,
        "model": str(args.model),
        "candidate_json": str(candidate_path),
        "manifest": str(args.manifest) if args.manifest else None,
        "split": args.split,
        "allow_val_unseen": bool(args.allow_val_unseen),
        "output_text": str(args.output_text),
        "debug_json": str(debug_path),
        "n_episodes": len(selected_text),
        "selection_distribution": dict(distribution),
        "selected_enhanced_count": selected_enhanced,
        "kept_original_count": kept_original,
        "score_summary": score_summary,
        "routing": {
            "lambda_break": lambda_break,
            "gamma_cost": gamma_cost,
            "margin": margin,
            "length_cost_weight": args.length_cost_weight,
        },
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(report_path.with_suffix(".json"), report)
    write_report(report_path, report)
    print(f"wrote selector text map: {args.output_text}")
    print(f"wrote debug: {debug_path}")
    print(f"wrote report: {report_path}")
    print("selection: " + " ".join(f"{k}:{distribution[k]}" for k in sorted(distribution)))


if __name__ == "__main__":
    main()
