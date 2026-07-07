#!/usr/bin/env python3
"""Feature extraction for learned Counterfactual Agent-Interface Selection.

The module is intentionally lightweight and dependency-free.  It reads the
NavIE candidate portfolio format produced by scripts/navie_generate_candidates.py
and emits structured, explainable features for each
agent / episode / semantic-interface candidate.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence


DIRECTION_WORDS = {
    "left",
    "right",
    "straight",
    "forward",
    "back",
    "backward",
    "around",
    "up",
    "down",
    "upstairs",
    "downstairs",
    "inside",
    "outside",
}
ORDINAL_WORDS = {
    "first",
    "second",
    "third",
    "fourth",
    "fifth",
    "sixth",
    "seventh",
    "eighth",
    "ninth",
    "tenth",
}
LANDMARK_WORDS = {
    "bed",
    "sofa",
    "couch",
    "chair",
    "table",
    "desk",
    "counter",
    "sink",
    "toilet",
    "shower",
    "bathroom",
    "bedroom",
    "kitchen",
    "hall",
    "hallway",
    "door",
    "doorway",
    "stairs",
    "staircase",
    "room",
    "living",
    "dining",
    "rug",
    "carpet",
    "window",
    "cabinet",
    "closet",
    "fireplace",
    "tv",
    "television",
    "fridge",
    "refrigerator",
    "picture",
    "painting",
    "mirror",
}
ACTION_VERBS = {
    "walk",
    "go",
    "move",
    "head",
    "turn",
    "enter",
    "exit",
    "continue",
    "proceed",
    "pass",
    "cross",
    "climb",
    "descend",
    "stop",
    "stand",
    "wait",
    "face",
    "follow",
}
STOP_CUES = {"stop", "wait", "stand", "destination", "end"}
CONTENT_STOPWORDS = {
    "a",
    "an",
    "the",
    "to",
    "of",
    "in",
    "on",
    "at",
    "for",
    "and",
    "or",
    "then",
    "there",
    "this",
    "that",
    "you",
    "your",
    "into",
    "through",
    "until",
    "when",
    "with",
    "from",
    "by",
    "is",
    "are",
    "be",
    "it",
    "step",
    "next",
    "finally",
    "first",
    "route",
    "order",
}

SEMANTIC_NAMES = [
    "original",
    "terminal_intent",
    "clause_sequencing",
    "route_order",
    "route_order_terminal_intent",
    "cais_learned_routing",
]

IDX_TO_SEMANTIC = {
    0: "original",
    1: "terminal_intent",
    2: "clause_sequencing",
    3: "route_order",
    4: "route_order_terminal_intent",
}

LABEL_TO_SEMANTIC = {
    "original": "original",
    "raw": "original",
    "goal_stop": "terminal_intent",
    "stop": "terminal_intent",
    "terminal": "terminal_intent",
    "terminal_intent": "terminal_intent",
    "goal_terminal": "terminal_intent",
    "then_sequence": "clause_sequencing",
    "sequenced": "clause_sequencing",
    "sequence": "clause_sequencing",
    "step_raw": "clause_sequencing",
    "step_action_norm": "clause_sequencing",
    "compact_action_norm": "clause_sequencing",
    "clause_sequencing": "clause_sequencing",
    "follow_order": "route_order",
    "route_order": "route_order",
    "order": "route_order",
    "order_stop": "route_order_terminal_intent",
    "route_order_terminal_intent": "route_order_terminal_intent",
    "follow_order_stop": "route_order_terminal_intent",
    "cais_learned_routing": "cais_learned_routing",
}

SEMANTIC_BASE_COST = {
    "original": 0.0,
    "terminal_intent": 0.05,
    "clause_sequencing": 0.08,
    "route_order": 0.06,
    "route_order_terminal_intent": 0.12,
    "cais_learned_routing": 0.0,
}


def read_json(path: Path) -> Any:
    with path.open() as f:
        return json.load(f)


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")
            n += 1
    return n


def select_structured_features(rows: Sequence[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    """Top-level sklearn transformer helper, kept here for stable joblib load."""
    return [row["features"] for row in rows]


def select_tfidf_text(rows: Sequence[Mapping[str, Any]]) -> List[str]:
    """Top-level sklearn transformer helper, kept here for stable joblib load."""
    return [str(row.get("tfidf_text", "")) for row in rows]


def guard_not_val_unseen(value: Optional[object], *, allow: bool, purpose: str) -> None:
    """Reject val_unseen use unless the caller explicitly opts in."""
    if allow or value is None:
        return
    text = str(value).lower()
    if "val_unseen" in text:
        raise SystemExit(
            f"refusing to use val_unseen for {purpose}: {value}. "
            "Pass --allow-val-unseen only after the model and routing policy are frozen."
        )


def normalize_key(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def words(text: str) -> List[str]:
    return re.findall(r"[a-z]+", (text or "").lower())


def content_words(text: str) -> List[str]:
    return [w for w in words(text) if w not in CONTENT_STOPWORDS]


def clean_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def safe_div(num: float, den: float, default: float = 0.0) -> float:
    if den == 0:
        return default
    return num / den


def bool_float(value: Any) -> float:
    return 1.0 if bool(value) else 0.0


def sentence_count(text: str) -> int:
    chunks = [x for x in re.split(r"[.!?]+", text or "") if x.strip()]
    return max(1, len(chunks)) if clean_spaces(text) else 0


def clause_count(text: str) -> int:
    text = clean_spaces(text)
    if not text:
        return 0
    rough = re.split(
        r"(?<=[.!?])\s+|;\s+|\s+(?:and\s+then|then)\s+|,\s+(?=(?:walk|go|move|head|turn|enter|exit|continue|stop|stand|wait)\b)",
        text,
        flags=re.I,
    )
    return max(1, len([x for x in rough if x.strip()]))


def count_in(text: str, vocab: set[str]) -> int:
    return sum(1 for w in words(text) if w in vocab)


def has_stop_cue(text: str) -> bool:
    return any(w in STOP_CUES for w in words(text))


def set_overlap_features(source: str, candidate: str) -> Dict[str, float]:
    src = set(content_words(source))
    cand = set(content_words(candidate))
    inter = src & cand
    union = src | cand
    return {
        "content_recall": safe_div(len(inter), len(src), 1.0),
        "content_precision": safe_div(len(inter), len(cand), 1.0),
        "content_jaccard": safe_div(len(inter), len(union), 1.0),
    }


def _semantic_from_arm_name(arm: Optional[str]) -> Optional[str]:
    if not arm:
        return None
    m = re.search(r"(?:^|_)c(\d+)$", str(arm))
    if not m:
        return None
    return IDX_TO_SEMANTIC.get(int(m.group(1)))


def semantic_interface_name(idx: Optional[object] = None, label: Optional[object] = None, arm: Optional[str] = None) -> str:
    for value in (label, arm):
        if value is None:
            continue
        key = normalize_key(value)
        if key in LABEL_TO_SEMANTIC:
            return LABEL_TO_SEMANTIC[key]
    from_arm = _semantic_from_arm_name(arm)
    if from_arm:
        return from_arm
    try:
        i = int(idx) if idx is not None else None
    except (TypeError, ValueError):
        i = None
    if i in IDX_TO_SEMANTIC:
        return IDX_TO_SEMANTIC[i]
    return normalize_key(label if label is not None else idx if idx is not None else "unknown")


def interface_cost(semantic_name: str, length_ratio: float, length_cost_weight: float = 0.25) -> float:
    base = SEMANTIC_BASE_COST.get(semantic_name, 0.10)
    return base + length_cost_weight * max(0.0, float(length_ratio) - 1.0)


def load_manifest(path: Optional[Path], *, allow_val_unseen: bool = False) -> Dict[str, Any]:
    if path is None:
        return {}
    guard_not_val_unseen(path, allow=allow_val_unseen, purpose="manifest")
    obj = read_json(path)
    if not isinstance(obj, dict):
        raise SystemExit(f"manifest must be a JSON object: {path}")
    guard_not_val_unseen(obj.get("source"), allow=allow_val_unseen, purpose="manifest source")
    guard_not_val_unseen(obj.get("candidate_json"), allow=allow_val_unseen, purpose="manifest candidate portfolio")
    return obj


def resolve_candidate_json(manifest: Mapping[str, Any], candidate_json: Optional[Path]) -> Path:
    if candidate_json is not None:
        return candidate_json
    candidate = manifest.get("candidate_json")
    if not candidate:
        raise SystemExit("provide --candidate-json or a manifest with candidate_json")
    return Path(str(candidate))


def load_candidate_records(path: Path, *, allow_val_unseen: bool = False) -> Dict[str, Dict[str, Any]]:
    guard_not_val_unseen(path, allow=allow_val_unseen, purpose="candidate portfolio")
    obj = read_json(path)
    if not isinstance(obj, dict):
        raise SystemExit(f"candidate portfolio must be a JSON object: {path}")
    records: Dict[str, Dict[str, Any]] = {}
    for episode_id, rec in obj.items():
        if not isinstance(rec, dict):
            raise SystemExit(f"candidate record for {episode_id} must be an object")
        source = str(rec.get("source", ""))
        candidates = rec.get("candidates", [])
        if not isinstance(candidates, list) or not candidates:
            raise SystemExit(f"candidate record for {episode_id} has no candidates list")
        records[str(episode_id)] = {"source": source, "candidates": candidates}
    return records


def arm_semantic_map(manifest: Mapping[str, Any]) -> Dict[int, str]:
    out: Dict[int, str] = {}
    for arm in manifest.get("arms", []) if isinstance(manifest.get("arms"), list) else []:
        if not isinstance(arm, dict):
            continue
        try:
            idx = int(arm.get("idx"))
        except (TypeError, ValueError):
            continue
        out[idx] = semantic_interface_name(idx, arm.get("label"), arm.get("arm"))
    return out


def audit_list_count(audit: Mapping[str, Any], key: str) -> float:
    value = audit.get(key, [])
    if isinstance(value, list):
        return float(len(value))
    if value:
        return 1.0
    return 0.0


def make_feature_dict(
    *,
    agent_id: str,
    episode_id: str,
    source_text: str,
    candidate_text: str,
    idx: int,
    label: str,
    semantic_name: str,
    audit: Mapping[str, Any],
) -> Dict[str, Any]:
    source_text = clean_spaces(source_text)
    candidate_text = clean_spaces(candidate_text)
    src_words = words(source_text)
    cand_words = words(candidate_text)
    src_word_n = len(src_words)
    cand_word_n = len(cand_words)
    src_clause_n = clause_count(source_text)
    cand_clause_n = clause_count(candidate_text)
    src_action_n = count_in(source_text, ACTION_VERBS)
    cand_action_n = count_in(candidate_text, ACTION_VERBS)
    src_direction_n = count_in(source_text, DIRECTION_WORDS)
    cand_direction_n = count_in(candidate_text, DIRECTION_WORDS)
    src_landmark_n = count_in(source_text, LANDMARK_WORDS)
    cand_landmark_n = count_in(candidate_text, LANDMARK_WORDS)
    src_ordinal_n = count_in(source_text, ORDINAL_WORDS)
    cand_ordinal_n = count_in(candidate_text, ORDINAL_WORDS)
    overlap = set_overlap_features(source_text, candidate_text)
    length_ratio = safe_div(cand_word_n, src_word_n, 1.0)
    char_ratio = safe_div(len(candidate_text), len(source_text), 1.0)
    source_stop = has_stop_cue(source_text)
    candidate_stop = has_stop_cue(candidate_text)
    lower_source = source_text.lower()
    lower_candidate = candidate_text.lower()
    feature: Dict[str, Any] = {
        "agent_id": str(agent_id),
        "interface_semantic": semantic_name,
        "interface_label": normalize_key(label),
        "interface_idx": float(idx),
        "is_original": bool_float(semantic_name == "original"),
        "semantic_base_cost": float(SEMANTIC_BASE_COST.get(semantic_name, 0.10)),
        "source_word_count": float(src_word_n),
        "candidate_word_count": float(cand_word_n),
        "candidate_source_word_ratio": float(length_ratio),
        "source_char_count": float(len(source_text)),
        "candidate_char_count": float(len(candidate_text)),
        "candidate_source_char_ratio": float(char_ratio),
        "source_sentence_count": float(sentence_count(source_text)),
        "candidate_sentence_count": float(sentence_count(candidate_text)),
        "source_clause_count": float(src_clause_n),
        "candidate_clause_count": float(cand_clause_n),
        "candidate_source_clause_delta": float(cand_clause_n - src_clause_n),
        "candidate_source_clause_ratio": float(safe_div(cand_clause_n, src_clause_n, 1.0)),
        "source_action_verb_count": float(src_action_n),
        "candidate_action_verb_count": float(cand_action_n),
        "candidate_source_action_delta": float(cand_action_n - src_action_n),
        "source_stop_cue": bool_float(source_stop),
        "candidate_stop_cue": bool_float(candidate_stop),
        "candidate_added_stop_cue": bool_float(candidate_stop and not source_stop),
        "candidate_dropped_stop_cue": bool_float(source_stop and not candidate_stop),
        "source_direction_count": float(src_direction_n),
        "candidate_direction_count": float(cand_direction_n),
        "candidate_source_direction_delta": float(cand_direction_n - src_direction_n),
        "source_landmark_count": float(src_landmark_n),
        "candidate_landmark_count": float(cand_landmark_n),
        "candidate_source_landmark_delta": float(cand_landmark_n - src_landmark_n),
        "source_ordinal_count": float(src_ordinal_n),
        "candidate_ordinal_count": float(cand_ordinal_n),
        "candidate_source_ordinal_delta": float(cand_ordinal_n - src_ordinal_n),
        "candidate_source_content_recall": float(overlap["content_recall"]),
        "candidate_source_content_precision": float(overlap["content_precision"]),
        "candidate_source_content_jaccard": float(overlap["content_jaccard"]),
        "candidate_exact_same": bool_float(source_text == candidate_text),
        "candidate_lower_same": bool_float(lower_source == lower_candidate),
        "candidate_has_follow_route_order": bool_float(bool(re.search(r"\bfollow\s+the\s+route\s+in\s+order\b", lower_candidate))),
        "candidate_has_step_index": bool_float(bool(re.search(r"\bstep\s+\d+\b", lower_candidate))),
        "candidate_has_then": bool_float(" then " in f" {lower_candidate} "),
        "candidate_has_finally": bool_float(" finally" in f" {lower_candidate}"),
        "candidate_has_terminal_phrase": bool_float(bool(re.search(r"\b(at the end|destination|stop)\b", lower_candidate))),
        "audit_passed": bool_float(audit.get("passed", False)),
        "audit_duplicate": bool_float(audit.get("duplicate", False)),
        "audit_length_ratio": float(audit.get("length_ratio", length_ratio) or 0.0),
        "audit_content_overlap": float(audit.get("content_overlap", overlap["content_recall"]) or 0.0),
        "audit_dropped_protected_count": audit_list_count(audit, "dropped_protected"),
        "audit_added_direction_count": audit_list_count(audit, "added_direction"),
        "audit_added_landmark_count": audit_list_count(audit, "added_landmark"),
        "audit_has_stop_if_source_had_stop": bool_float(audit.get("has_stop_if_source_had_stop", True)),
    }
    if not math.isfinite(feature["candidate_source_word_ratio"]):
        feature["candidate_source_word_ratio"] = 1.0
    return feature


def candidate_feature_rows(
    candidate_records: Mapping[str, Mapping[str, Any]],
    *,
    agent_id: str,
    manifest: Optional[Mapping[str, Any]] = None,
    use_used_text: bool = True,
) -> List[Dict[str, Any]]:
    manifest_semantics = arm_semantic_map(manifest or {})
    rows: List[Dict[str, Any]] = []
    for episode_id in sorted(candidate_records, key=lambda x: str(x)):
        rec = candidate_records[episode_id]
        source_text = clean_spaces(str(rec.get("source", "")))
        candidates = rec.get("candidates", [])
        if not isinstance(candidates, list):
            continue
        for cand in candidates:
            if not isinstance(cand, dict):
                continue
            try:
                idx = int(cand.get("idx", 0))
            except (TypeError, ValueError):
                idx = 0
            label = str(cand.get("label", "original" if idx == 0 else idx))
            semantic_name = manifest_semantics.get(idx) or semantic_interface_name(idx, label)
            candidate_text = clean_spaces(str(cand.get("used_text" if use_used_text else "text", cand.get("text", ""))))
            raw_candidate_text = clean_spaces(str(cand.get("text", candidate_text)))
            audit = cand.get("audit", {})
            if not isinstance(audit, dict):
                audit = {}
            features = make_feature_dict(
                agent_id=agent_id,
                episode_id=str(episode_id),
                source_text=source_text,
                candidate_text=candidate_text,
                idx=idx,
                label=label,
                semantic_name=semantic_name,
                audit=audit,
            )
            rows.append(
                {
                    "episode_id": str(episode_id),
                    "agent_id": str(agent_id),
                    "interface_semantic": semantic_name,
                    "interface_label": normalize_key(label),
                    "source_text": source_text,
                    "candidate_text": candidate_text,
                    "raw_candidate_text": raw_candidate_text,
                    "audit": dict(audit),
                    "features": features,
                    "tfidf_text": f"{source_text} [SEP] {candidate_text}",
                }
            )
    return rows


def feature_schema() -> Dict[str, Any]:
    sample = make_feature_dict(
        agent_id="agent",
        episode_id="episode",
        source_text="Walk forward and stop.",
        candidate_text="Follow the route in order. Walk forward and stop.",
        idx=3,
        label="follow_order",
        semantic_name="route_order",
        audit={"passed": True},
    )
    numeric = sorted(k for k, v in sample.items() if isinstance(v, (int, float)))
    categorical = sorted(k for k, v in sample.items() if isinstance(v, str))
    return {
        "semantic_names": SEMANTIC_NAMES,
        "semantic_base_cost": SEMANTIC_BASE_COST,
        "numeric_features": numeric,
        "categorical_features": categorical,
        "tfidf_text": "source_text [SEP] candidate_text",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--candidate-json", type=Path, default=None)
    parser.add_argument("--agent-id", default="unknown_agent")
    parser.add_argument("--output-jsonl", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--allow-val-unseen", action="store_true")
    args = parser.parse_args()

    manifest = load_manifest(args.manifest, allow_val_unseen=args.allow_val_unseen)
    candidate_path = resolve_candidate_json(manifest, args.candidate_json)
    records = load_candidate_records(candidate_path, allow_val_unseen=args.allow_val_unseen)
    rows = candidate_feature_rows(records, agent_id=args.agent_id, manifest=manifest)
    if args.limit > 0:
        keep_ids = set(sorted(records)[: args.limit])
        rows = [row for row in rows if row["episode_id"] in keep_ids]

    dist = Counter(row["interface_semantic"] for row in rows)
    if args.output_jsonl:
        n = write_jsonl(args.output_jsonl, rows)
        print(f"wrote {n} feature rows -> {args.output_jsonl}")
    else:
        for row in rows[:10]:
            print(json.dumps(row, sort_keys=True))
    print("semantic distribution: " + " ".join(f"{k}:{dist[k]}" for k in sorted(dist)))


if __name__ == "__main__":
    main()
