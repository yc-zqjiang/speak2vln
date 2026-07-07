#!/usr/bin/env python3
"""Generate Navigation-aware Instruction Enhancement (NavIE) candidates.

The output is intentionally compatible with scripts/build_ir2r_variant.py:
one {instr_id: text} JSON per candidate arm, plus a manifest consumed by
scripts/navie_select_candidates.py.

This first generator is deterministic and offline. It creates structured,
agent-oriented candidates and applies a conservative faithfulness audit. A
future LLM generator can write the same manifest/text files.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


C2 = Path("/home/kj/GSA_family/contribution2")
DEFAULT_SOURCE = C2 / "experiments/ir2r_user/ir2r_val_unseen.json"
DEFAULT_OUT = C2 / "experiments/navie"

DIRECTION_WORDS = {
    "left", "right", "straight", "forward", "back", "backward", "around",
    "up", "down", "upstairs", "downstairs", "inside", "outside",
}
ORDINAL_WORDS = {"first", "second", "third", "fourth", "fifth"}
LANDMARK_WORDS = {
    "bed", "sofa", "couch", "chair", "table", "desk", "counter", "sink",
    "toilet", "shower", "bathroom", "bedroom", "kitchen", "hall", "hallway",
    "door", "doorway", "stairs", "staircase", "room", "living", "dining",
    "rug", "carpet", "window", "cabinet", "closet", "fireplace", "tv",
}
PROTECTED_WORDS = DIRECTION_WORDS | ORDINAL_WORDS | LANDMARK_WORDS
STOP_WORDS = {"stop", "wait", "stand"}
CONTENT_STOPWORDS = {
    "a", "an", "the", "to", "of", "in", "on", "at", "for", "and", "or",
    "then", "there", "this", "that", "you", "your", "into", "through",
    "until", "when", "with", "from", "by", "is", "are", "be", "it",
    "step", "next", "finally", "first",
}


def words(text: str) -> List[str]:
    return re.findall(r"[a-z]+", text.lower())


def clean_spaces(text: str) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    text = re.sub(r"\band\s+and\b", "and", text, flags=re.I)
    text = re.sub(r"\bin\s+to\b", "into", text, flags=re.I)
    return text


def cap_first(text: str) -> str:
    text = text.strip()
    if not text:
        return text
    return text[0].upper() + text[1:]


def strip_clause(text: str) -> str:
    text = clean_spaces(text)
    text = re.sub(r"^[,.;:\s]*(and\s+)?", "", text, flags=re.I)
    text = text.strip(" ,;:.")
    return cap_first(text)


def ensure_sentence(text: str) -> str:
    text = strip_clause(text)
    if not text:
        return text
    return text if text[-1] in ".!?" else text + "."


def split_clauses(text: str) -> List[str]:
    text = clean_spaces(text)
    rough = re.split(r"(?<=[.!?])\s+|;\s+", text)
    clauses: List[str] = []
    for part in rough:
        part = part.strip()
        if not part:
            continue
        # Split only at explicit sequencing markers or at a comma followed by a
        # new navigation verb. Plain comma splits are too risky for landmarks.
        subparts = re.split(r"\s*(?:,\s*)?(?:and\s+then|then)\s+", part, flags=re.I)
        for sp in subparts:
            subclauses = re.split(
                r",\s+(?=(?:walk|go|move|head|turn|enter|exit|continue|stop|stand|wait)\b)",
                sp,
                flags=re.I,
            )
            for clause in subclauses:
                clause = strip_clause(clause)
                if clause:
                    clauses.append(clause)
    if not clauses and text:
        clauses = [strip_clause(text)]
    merged: List[str] = []
    i = 0
    while i < len(clauses):
        cur = clauses[i]
        low = cur.lower()
        if (
            i + 1 < len(clauses)
            and (low.startswith(("once ", "when ", "after ", "before ")) or low in {"once inside"})
        ):
            merged.append(f"{cur}, {clauses[i + 1][0].lower()}{clauses[i + 1][1:]}")
            i += 2
        else:
            merged.append(cur)
            i += 1
    return merged


def normalize_actions(text: str) -> str:
    out = strip_clause(text)
    replacements = [
        (r"\bmake a right\b", "turn right"),
        (r"\bmake right\b", "turn right"),
        (r"\bmake a left\b", "turn left"),
        (r"\bmake left\b", "turn left"),
        (r"\bwalk\b", "move"),
        (r"(?<!to )\bgo\b", "move"),
        (r"\bhead\b", "move"),
        (r"\bproceed\b", "move"),
        (r"\bwait\b", "stop"),
        (r"\bstand\b", "stop"),
    ]
    for pat, repl in replacements:
        out = re.sub(pat, repl, out, flags=re.I)
    out = clean_spaces(out)
    return cap_first(out)


def step_candidate(text: str, normalize: bool = False) -> str:
    clauses = split_clauses(text)
    if normalize:
        clauses = [normalize_actions(c) for c in clauses]
    return " ".join(f"Step {i}: {ensure_sentence(c)}" for i, c in enumerate(clauses, 1))


def sequenced_candidate(text: str, normalize: bool = False) -> str:
    clauses = split_clauses(text)
    if normalize:
        clauses = [normalize_actions(c) for c in clauses]
    if len(clauses) == 1:
        return ensure_sentence(clauses[0])
    labels = ["First", "Next", "Then"]
    out = []
    for i, clause in enumerate(clauses):
        if i == 0:
            label = labels[0]
        elif i == len(clauses) - 1:
            label = "Finally"
        else:
            label = labels[min(i, len(labels) - 1)]
        out.append(f"{label}, {ensure_sentence(clause)[0].lower()}{ensure_sentence(clause)[1:]}")
    return " ".join(out)


def compact_candidate(text: str) -> str:
    clauses = [normalize_actions(c) for c in split_clauses(text)]
    if not clauses:
        return clean_spaces(text)
    return ". Then, ".join(ensure_sentence(c).rstrip(".") for c in clauses) + "."


def has_stop_cue(text: str) -> bool:
    return any(w in STOP_WORDS for w in words(text))


def lower_first(text: str) -> str:
    text = text.strip()
    if not text:
        return text
    if re.search(r"[A-Z]", text) and text.upper() == text:
        return text.lower()
    return text[0].lower() + text[1:]


def then_sequence_candidate(text: str) -> str:
    clauses = split_clauses(text)
    if not clauses:
        return ensure_sentence(text)
    out = [ensure_sentence(clauses[0])]
    for clause in clauses[1:]:
        out.append(f"Then {lower_first(ensure_sentence(clause))}")
    return " ".join(out)


def goal_stop_candidate(text: str) -> str:
    base = ensure_sentence(clean_spaces(text))
    if has_stop_cue(base):
        return base
    return f"{base} At the end, stop at the destination."


def follow_order_candidate(text: str) -> str:
    return f"Follow the route in order. {ensure_sentence(clean_spaces(text))}"


def order_stop_candidate(text: str) -> str:
    base = goal_stop_candidate(then_sequence_candidate(text))
    return f"Follow the route in order. {base}"


def classic_candidate_pool(text: str) -> List[Tuple[str, str]]:
    return [
        ("step_raw", step_candidate(text, normalize=False)),
        ("step_action_norm", step_candidate(text, normalize=True)),
        ("sequenced", sequenced_candidate(text, normalize=False)),
        ("compact_action_norm", compact_candidate(text)),
    ]


def vla_candidate_pool(text: str) -> List[Tuple[str, str]]:
    # VLA / embodied-LLM agents are sensitive to explicit route-following and
    # stop cues, while older VLN encoders are hurt by heavy "Step 1:" rewrites.
    # Keep the first arms short and low-risk; put prompt-like variants later.
    return [
        ("goal_stop", goal_stop_candidate(text)),
        ("then_sequence", then_sequence_candidate(text)),
        ("follow_order", follow_order_candidate(text)),
        ("order_stop", order_stop_candidate(text)),
    ]


def candidate_pool(text: str, profile: str = "classic") -> List[Tuple[str, str]]:
    if profile == "classic":
        return classic_candidate_pool(text)
    if profile == "vla":
        return vla_candidate_pool(text)
    raise ValueError(f"unknown candidate profile: {profile}")


def audit_candidate(source: str, candidate: str) -> Dict[str, object]:
    sw, cw = words(source), words(candidate)
    sc, cc = Counter(sw), Counter(cw)
    dropped = sorted(w for w in PROTECTED_WORDS if cc[w] < sc[w])
    added_direction = sorted(w for w in DIRECTION_WORDS if sc[w] == 0 and cc[w] > 0)
    added_landmark = sorted(w for w in LANDMARK_WORDS if sc[w] == 0 and cc[w] > 0)
    src_content = {w for w in sw if w not in CONTENT_STOPWORDS}
    cand_content = {w for w in cw if w not in CONTENT_STOPWORDS}
    overlap = len(src_content & cand_content) / max(1, len(src_content))
    ratio = len(cw) / max(1, len(sw))
    has_stop = any(w in cw for w in STOP_WORDS) or not any(w in sw for w in STOP_WORDS)
    passed = (
        not dropped
        and not added_direction
        and not added_landmark
        and 0.55 <= ratio <= 2.60
        and overlap >= 0.50
        and has_stop
    )
    return {
        "passed": bool(passed),
        "dropped_protected": dropped,
        "added_direction": added_direction,
        "added_landmark": added_landmark,
        "length_ratio": round(ratio, 4),
        "content_overlap": round(overlap, 4),
        "has_stop_if_source_had_stop": bool(has_stop),
    }


def load_source(path: Path) -> Dict[str, str]:
    obj = json.load(open(path))
    out: Dict[str, str] = {}
    if isinstance(obj, dict) and "tours" in obj:
        for tour in obj["tours"]:
            for ep in tour.get("episodes", []):
                out[str(ep["instr_id"])] = ep.get("instruction", "")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, str):
                out[str(k)] = v
            elif isinstance(v, dict) and "instruction" in v:
                out[str(k)] = str(v["instruction"])
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, dict):
                if "instr_id" in item and "instruction" in item:
                    out[str(item["instr_id"])] = str(item["instruction"])
                elif "path_id" in item and "instructions" in item:
                    for j, instr in enumerate(item["instructions"]):
                        out[f"{item['path_id']}_{j}"] = instr
    if not out:
        raise SystemExit(f"no instructions found in {path}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--arm-prefix", default="navie")
    ap.add_argument("--num-enhanced", type=int, default=4,
                    help="number of enhanced arms; c00 is always original")
    ap.add_argument("--profile", choices=["classic", "vla"], default="classic",
                    help="candidate profile; classic preserves the original R2R/IR2R arms")
    ap.add_argument("--limit", type=int, default=0,
                    help="optional prefix limit for quick generation tests")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    source = load_source(args.source)
    ids = sorted(source)
    if args.limit > 0:
        ids = ids[: args.limit]
        source = {i: source[i] for i in ids}

    template_pool = candidate_pool("walk forward and stop", args.profile)
    n_enh = max(0, min(args.num_enhanced, len(template_pool)))
    arms = [{"idx": 0, "arm": f"{args.arm_prefix}_c00", "label": "original"}]
    arms += [
        {"idx": i, "arm": f"{args.arm_prefix}_c{i:02d}", "label": template_pool[i - 1][0]}
        for i in range(1, n_enh + 1)
    ]

    arm_texts = {a["idx"]: {} for a in arms}
    candidate_records = {}
    fail_counts = Counter()
    for iid, text in source.items():
        recs = [{
            "idx": 0,
            "label": "original",
            "text": clean_spaces(text),
            "audit": {"passed": True},
            "used_text": clean_spaces(text),
        }]
        pool = candidate_pool(text, args.profile)
        seen = {clean_spaces(text).lower()}
        for idx, (label, cand) in enumerate(pool[:n_enh], 1):
            cand = clean_spaces(cand)
            audit = audit_candidate(text, cand)
            if cand.lower() in seen:
                audit = dict(audit)
                audit["passed"] = False
                audit["duplicate"] = True
            seen.add(cand.lower())
            used = cand if audit["passed"] else clean_spaces(text)
            if not audit["passed"]:
                fail_counts[idx] += 1
            recs.append({
                "idx": idx,
                "label": label,
                "text": cand,
                "audit": audit,
                "used_text": used,
            })
        candidate_records[iid] = {"source": clean_spaces(text), "candidates": recs}
        for rec in recs:
            arm_texts[rec["idx"]][iid] = rec["used_text"]

    for arm in arms:
        path = args.out_dir / f"{arm['arm']}.json"
        json.dump(arm_texts[arm["idx"]], open(path, "w"), indent=2)
        arm["text_json"] = str(path)
        arm["n"] = len(arm_texts[arm["idx"]])
        if arm["idx"] > 0:
            arm["n_failed_faithfulness"] = int(fail_counts[arm["idx"]])

    cand_path = args.out_dir / f"{args.arm_prefix}_candidates.json"
    json.dump(candidate_records, open(cand_path, "w"), indent=2)
    manifest = {
        "source": str(args.source),
        "profile": args.profile,
        "candidate_json": str(cand_path),
        "out_dir": str(args.out_dir),
        "arm_prefix": args.arm_prefix,
        "num_instructions": len(source),
        "num_enhanced": n_enh,
        "arms": arms,
        "notes": "c00 is original; c01.. are deterministic NavIE candidates with failed candidates replaced by original text.",
    }
    man_path = args.out_dir / f"{args.arm_prefix}_manifest.json"
    json.dump(manifest, open(man_path, "w"), indent=2)

    print(f"wrote {man_path}")
    print(f"wrote {cand_path}")
    for arm in arms:
        msg = f"{arm['arm']}: {arm['text_json']}"
        if arm["idx"] > 0:
            msg += f"  failed={arm.get('n_failed_faithfulness', 0)}"
        print(msg)


if __name__ == "__main__":
    main()
