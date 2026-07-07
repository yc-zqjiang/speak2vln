#!/usr/bin/env python3
"""CERTIN plug-in repairer analysis.

Reuses existing frozen-navigator per-episode results to test whether the same
CERTIN repair-or-keep certificate can wrap repairers other than SCFE. No
navigator evaluation or model inference is run here.

Output:
  experiments/certin/plugin_repairers.md
"""
import difflib
import glob
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.certin_cert2 import certify_user, DELTA, BOUND  # noqa: E402

USERS = ["moira", "sheldon"]
ALPHAS = [0.05, 0.08, 0.10]
OUT = ROOT / "experiments" / "certin" / "plugin_repairers.md"


def load_success(path):
    path = Path(path)
    if path.is_dir():
        cands = sorted(path.glob("Validation_*.json")) or sorted(path.glob("*.json"))
        if not cands:
            raise FileNotFoundError(f"no json found under {path}")
        path = cands[0]
    obj = json.load(open(path))
    if isinstance(obj, dict) and isinstance(obj.get("success"), dict):
        return obj["success"]
    if isinstance(obj, dict) and len(obj) == 1:
        inner = next(iter(obj.values()))
        if isinstance(inner, dict) and isinstance(inner.get("per_ep_success"), dict):
            return inner["per_ep_success"]
    return obj


def load_text(path):
    obj = json.load(open(path))
    if not isinstance(obj, dict):
        raise TypeError(f"expected id->text dict: {path}")
    return obj


def edit_mag(a, b):
    return 1.0 - difflib.SequenceMatcher(None, a.lower().split(), b.lower().split()).ratio()


def first_existing(*paths):
    for p in paths:
        if Path(p).exists():
            return p
    raise FileNotFoundError("none exists: " + ", ".join(map(str, paths)))


def arm_specs(user):
    raw_success = ROOT / f"experiments/exp3_official/per_ep_canon_{user}_all_raw"
    raw_text = ROOT / f"experiments/exp3/{user}_all_s627_test_raw.json"
    return [
        {
            "label": "SCFE",
            "success": ROOT / f"experiments/exp3_official/per_ep_canon_{user}_all_s627_rewrite",
            "text": ROOT / f"experiments/exp3/{user}_all_s627_test_trained_rewrite.json",
            "raw_success": raw_success,
            "raw_text": raw_text,
        },
        {
            "label": "Qwen zero-shot",
            "success": ROOT / f"experiments/gate1/per_ep_canon_Res_{user}_qwenzs",
            "text": ROOT / f"experiments/exp2/smallllm_qwen2.5-vl-7b_Residential_{user}_zeroshot.json",
            "raw_success": raw_success,
            "raw_text": raw_text,
        },
        {
            "label": "Qwen few-shot",
            "success": ROOT / f"experiments/gate1/per_ep_canon_Res_{user}_qwenfs",
            "text": ROOT / f"experiments/exp2/smallllm_qwen2.5-vl-7b_Residential_{user}_fewshot.json",
            "raw_success": raw_success,
            "raw_text": raw_text,
        },
        {
            "label": "LLM-oracle",
            "success": first_existing(
                ROOT / f"experiments/exp3_official/per_ep_canon_{user}_oracle",
                ROOT / f"experiments/gate1/per_ep_canon_oracle_{user}",
            ),
            "text": ROOT / f"experiments/exp3/{user}_oracle_test.json",
            "raw_success": raw_success,
            "raw_text": raw_text,
        },
    ]


def rows_for(spec):
    raw_s = load_success(spec["raw_success"])
    rw_s = load_success(spec["success"])
    raw_t = load_text(spec["raw_text"])
    rw_t = load_text(spec["text"])
    # Keep the same episode order as scripts/novelty_substrate.py. The WSR
    # betting bound uses predictable fractions, so this avoids changing reported
    # SCFE certificate values through an arbitrary id sort.
    ids = [i for i in raw_s if i in rw_s and i in raw_t and i in rw_t]
    if not ids:
        raise RuntimeError(f"0 shared ids for {spec['label']}")
    rows = []
    for i in ids:
        rows.append(
            {
                "id": i,
                "raw": int(raw_s[i]),
                "rewrite": int(rw_s[i]),
                "raw_text": raw_t[i],
                "rewrite_text": rw_t[i],
                "edit": edit_mag(raw_t[i], rw_t[i]),
            }
        )
    return rows


def always(rows):
    n = len(rows)
    nb = 100 * sum(r["rewrite"] - r["raw"] for r in rows) / n
    harm = 100 * sum(1 for r in rows if r["raw"] == 1 and r["rewrite"] == 0) / n
    return nb, harm


def cert_cell(rows, alpha):
    certs = [r for r in certify_user(rows, alpha) if r["cert"]]
    if certs:
        best = max(certs, key=lambda r: r["cov"])
        return f'{best["cov"]*100:.0f}% / {best["ub_harm"]*100:.1f}% / **{best["lb_nb"]*100:+.1f}**'
    harm_ok = [r for r in certify_user(rows, alpha) if r["ub_harm"] <= alpha]
    if harm_ok:
        best = max(harm_ok, key=lambda r: r["lb_nb"])
        return f'no cert ({best["lb_nb"]*100:+.1f})'
    return "no cert"


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# CERTIN plug-in repairers (delta={DELTA}, bound={BOUND}, seed=627)\n",
        "Same frozen GR-DUET, same Residential held-out episode ids. "
        "The score is each repairer's word-level edit magnitude against the raw styled instruction. "
        "Cells are coverage / harm-UB / **certified NB floor g\\***. "
        "This is a post-hoc certificate over already evaluated arms, not a new navigator run.\n",
        "| user | repairer | n | always-repair ΔSR (harm) | "
        + " | ".join(f"α={a:.2f}" for a in ALPHAS)
        + " |",
        "|" + "---|" * (4 + len(ALPHAS)),
    ]
    summary = []
    for user in USERS:
        for spec in arm_specs(user):
            rows = rows_for(spec)
            nb, harm = always(rows)
            cells = [user, spec["label"], str(len(rows)), f"{nb:+.1f} ({harm:.1f}%)"]
            cells.extend(cert_cell(rows, a) for a in ALPHAS)
            lines.append("| " + " | ".join(cells) + " |")
            summary.append((user, spec["label"], nb, harm, rows))

    lines.extend(
        [
            "",
            "Interpretation: CERTIN is repairer-agnostic in validity, but a repairer still needs "
            "positive paired headroom and a score that concentrates help. Qwen few-shot is a useful "
            "stress test: it has strong always-repair headroom on moira but weak headroom on sheldon, "
            "so the certificate is non-vacuous only where the wrapped repairer supplies enough signal.",
        ]
    )
    txt = "\n".join(lines) + "\n"
    OUT.write_text(txt)
    print(txt)
    print(f"[written {OUT}]")


if __name__ == "__main__":
    main()
