#!/usr/bin/env python3
"""Synthetic dry-run for learned CAIS feature, train, and apply CLIs.

This creates a temporary non-val_unseen portfolio and mock per-episode results.
It does not read existing experiment labels and does not run any navigator eval.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(obj, f, indent=2, sort_keys=True)


def run(cmd: list[str]) -> None:
    print("+ " + " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)


def build_candidates() -> dict:
    sources = {
        "e01": "Walk out of the bedroom, turn left, and stop near the rug.",
        "e02": "Go down the hallway and wait by the sofa.",
        "e03": "Exit the kitchen, pass the table, and stop at the door.",
        "e04": "Turn right into the living room and stop by the chair.",
        "e05": "Walk straight past the counter and stop near the stairs.",
        "e06": "Leave the bathroom, go forward, and wait near the mirror.",
        "e07": "Head through the doorway and stop by the window.",
        "e08": "Move around the table, turn left, and stand by the cabinet.",
    }
    out = {}
    for episode_id, source in sources.items():
        out[episode_id] = {
            "source": source,
            "candidates": [
                {
                    "idx": 0,
                    "label": "original",
                    "text": source,
                    "used_text": source,
                    "audit": {"passed": True},
                },
                {
                    "idx": 1,
                    "label": "goal_stop",
                    "text": source + " At the end, stop at the destination.",
                    "used_text": source + " At the end, stop at the destination.",
                    "audit": {"passed": True, "length_ratio": 1.35, "content_overlap": 1.0},
                },
                {
                    "idx": 2,
                    "label": "then_sequence",
                    "text": source.replace(", and ", ". Then "),
                    "used_text": source.replace(", and ", ". Then "),
                    "audit": {"passed": True, "length_ratio": 1.05, "content_overlap": 1.0},
                },
                {
                    "idx": 3,
                    "label": "follow_order",
                    "text": "Follow the route in order. " + source,
                    "used_text": "Follow the route in order. " + source,
                    "audit": {"passed": True, "length_ratio": 1.18, "content_overlap": 1.0},
                },
                {
                    "idx": 4,
                    "label": "order_stop",
                    "text": "Follow the route in order. " + source + " At the end, stop at the destination.",
                    "used_text": "Follow the route in order. " + source + " At the end, stop at the destination.",
                    "audit": {"passed": True, "length_ratio": 1.50, "content_overlap": 1.0},
                },
            ],
        }
    return out


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="learned_cais_smoke_") as tmp:
        work = Path(tmp)
        candidates = work / "mock_candidates.json"
        manifest = work / "mock_manifest.json"
        result_dir = work / "results"
        model_dir = work / "model"
        apply_dir = work / "apply"
        write_json(candidates, build_candidates())
        write_json(
            manifest,
            {
                "candidate_json": str(candidates),
                "out_dir": str(work),
                "arm_prefix": "mock_navie",
                "arms": [
                    {"idx": 0, "arm": "mock_original", "label": "original", "text_json": ""},
                    {"idx": 1, "arm": "mock_terminal_intent", "label": "goal_stop", "text_json": ""},
                    {"idx": 2, "arm": "mock_clause_sequencing", "label": "then_sequence", "text_json": ""},
                    {"idx": 3, "arm": "mock_route_order", "label": "follow_order", "text_json": ""},
                    {"idx": 4, "arm": "mock_route_order_terminal_intent", "label": "order_stop", "text_json": ""},
                ],
            },
        )
        success = {
            "original": {"e01": 0, "e02": 1, "e03": 0, "e04": 1, "e05": 0, "e06": 1, "e07": 0, "e08": 1},
            "terminal_intent": {"e01": 1, "e02": 1, "e03": 0, "e04": 0, "e05": 1, "e06": 1, "e07": 0, "e08": 1},
            "clause_sequencing": {"e01": 0, "e02": 1, "e03": 1, "e04": 1, "e05": 0, "e06": 0, "e07": 1, "e08": 1},
            "route_order": {"e01": 1, "e02": 0, "e03": 1, "e04": 1, "e05": 0, "e06": 1, "e07": 1, "e08": 0},
            "route_order_terminal_intent": {"e01": 1, "e02": 1, "e03": 1, "e04": 0, "e05": 1, "e06": 0, "e07": 1, "e08": 1},
        }
        for semantic, data in success.items():
            write_json(result_dir / f"{semantic}.json", {"success": data})

        features_jsonl = work / "features.jsonl"
        run(
            [
                sys.executable,
                str(SCRIPTS / "learned_cais_features.py"),
                "--manifest",
                str(manifest),
                "--agent-id",
                "smoke_agent",
                "--output-jsonl",
                str(features_jsonl),
            ]
        )
        train_cmd = [
            sys.executable,
            str(SCRIPTS / "train_learned_cais.py"),
            "--manifest",
            str(manifest),
            "--agent-id",
            "smoke_agent",
            "--split",
            "mock_dev",
            "--output-dir",
            str(model_dir),
            "--dev-fraction",
            "0.25",
            "--max-tfidf-features",
            "128",
        ]
        for semantic in success:
            train_cmd.extend(["--result", f"{semantic}={result_dir / (semantic + '.json')}"])
        run(train_cmd)
        selector_path = apply_dir / "learned_selector_text.json"
        run(
            [
                sys.executable,
                str(SCRIPTS / "apply_learned_cais.py"),
                "--model",
                str(model_dir / "model.joblib"),
                "--manifest",
                str(manifest),
                "--split",
                "mock_dev",
                "--output-text",
                str(selector_path),
            ]
        )
        selected = json.load(selector_path.open())
        report = json.load((apply_dir / "learned_selector_text_report.json").open())
        assert len(selected) == 8, len(selected)
        assert report["n_episodes"] == 8, report
        assert "val_unseen" not in str(work)
        print(f"smoke test passed in {work}")


if __name__ == "__main__":
    main()
