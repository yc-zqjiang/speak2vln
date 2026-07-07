#!/usr/bin/env python3
"""Select NavIE candidates with frozen-navigator feedback.

Main selector: choose the candidate with the lowest frozen-policy action entropy
per instruction. This is a no-label VLN-in-the-loop signal. If original c00 is
available, an enhanced candidate must beat c00 by --entropy-margin; otherwise the
selector keeps the original instruction.

Also reports an oracle upper bound from per-episode success. The oracle is only
for headroom analysis and should not be used as the primary method.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple


C2 = Path("/home/kj/GSA_family/contribution2")
DEFAULT_EVAL_ROOT = C2 / "experiments/ir2r_user/eval"


def load_json(path: Path):
    return json.load(open(path))


def load_arm_text(path: str) -> Dict[str, str]:
    return {str(k): str(v) for k, v in load_json(Path(path)).items()}


def result_path(eval_root: Path, arm: str) -> Optional[Path]:
    p = eval_root / arm / "logs" / "ir2r_results_best_ir2r.json"
    if p.exists():
        return p
    cands = sorted((eval_root / arm / "logs").glob("ir2r_results_*.json"))
    return cands[0] if cands else None


def entropy_path(eval_root: Path, arm: str) -> Optional[Path]:
    p = eval_root / arm / "logs" / "ir2r_entropy_best_ir2r.json"
    if p.exists():
        return p
    cands = sorted((eval_root / arm / "logs").glob("ir2r_entropy_*.json"))
    return cands[0] if cands else None


def load_result(eval_root: Path, arm: str) -> Tuple[Optional[dict], Optional[dict]]:
    p = result_path(eval_root, arm)
    if p:
        obj = load_json(p)
        inner = obj.get(arm) if isinstance(obj, dict) else None
        if inner is None and isinstance(obj, dict) and len(obj) == 1:
            inner = next(iter(obj.values()))
        if isinstance(inner, dict):
            return inner, inner.get("per_ep_success")

    # Generic R2R/GSA per-episode schema written by r2r/main_nav.py:
    # eval_root/<arm>/per_ep/<split>.json = {"metrics": ..., "success": ...}
    per_ep_dir = eval_root / arm / "per_ep"
    cands = sorted(per_ep_dir.glob("*.json")) if per_ep_dir.exists() else []
    cands = [x for x in cands if x.name != "entropy.json"]
    if not cands:
        return None, None
    obj = load_json(cands[0])
    metrics = dict(obj.get("metrics", {}))
    metrics.setdefault("n_episodes", obj.get("n", len(obj.get("success", {}))))
    if "ndtw" not in metrics and "nDTW" in metrics:
        metrics["ndtw"] = metrics["nDTW"]
    return metrics, obj.get("success")


def load_entropy(eval_root: Path, arm: str) -> Optional[Dict[str, dict]]:
    p = entropy_path(eval_root, arm)
    if not p:
        p = eval_root / arm / "per_ep" / "entropy.json"
    if not p.exists():
        return None
    return load_json(p)


def metric_row(label: str, metrics: Optional[dict], base_sr: Optional[float]) -> str:
    if not metrics:
        return f"| {label} | not run | - | - | - | - |"
    dsr = metrics["sr"] - base_sr if base_sr is not None else float("nan")
    n = metrics.get("n_episodes", metrics.get("n", "-"))
    ndtw = metrics.get("ndtw", metrics.get("nDTW", 0.0))
    return (
        f"| {label} | {n} | "
        f"{metrics['sr']:.2f} | {dsr:+.2f} | {metrics['spl']:.2f} | {ndtw:.2f} |"
    )


def metric_value(metrics: dict, key: str) -> float:
    if key == "ndtw":
        return float(metrics.get("ndtw", metrics.get("nDTW", 0.0)))
    return float(metrics.get(key, 0.0))


def entropy_value(ent: Optional[Dict[str, dict]], iid: str, field: str) -> Optional[float]:
    if not ent or iid not in ent:
        return None
    val = ent[iid]
    if isinstance(val, dict):
        return float(val.get(field, val.get("mean", 0.0)))
    return float(val)


def mcnemar(raw: Dict[str, int], arm: Dict[str, int]) -> Tuple[int, int, float, float, float]:
    ids = sorted(set(raw) & set(arm))
    if not ids:
        return 0, 0, float("nan"), float("nan"), float("nan")
    sr_raw = 100.0 * sum(int(raw[i]) for i in ids) / len(ids)
    sr_arm = 100.0 * sum(int(arm[i]) for i in ids) / len(ids)
    b = sum(1 for i in ids if int(arm[i]) == 1 and int(raw[i]) == 0)
    c = sum(1 for i in ids if int(arm[i]) == 0 and int(raw[i]) == 1)
    disc = b + c
    chi2 = (abs(b - c) - 1) ** 2 / disc if disc else 0.0
    p = math.erfc(math.sqrt(chi2 / 2)) if disc else 1.0
    return b, c, p, sr_raw, sr_arm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--eval-root", type=Path, default=DEFAULT_EVAL_ROOT)
    ap.add_argument("--entropy-field", default="mean", choices=["mean", "max"])
    ap.add_argument("--entropy-margin", type=float, default=0.0,
                    help="enhanced candidate must lower entropy vs original by this margin")
    ap.add_argument("--output-text", type=Path, default=None)
    ap.add_argument("--oracle-text", type=Path, default=None)
    ap.add_argument("--selected-arm", default="",
                    help="optional evaluated selector arm to include in summary")
    ap.add_argument("--summary", type=Path, default=None)
    args = ap.parse_args()

    manifest = load_json(args.manifest)
    out_dir = Path(manifest["out_dir"])
    prefix = manifest["arm_prefix"]
    output_text = args.output_text or (out_dir / f"{prefix}_entropy.json")
    oracle_text = args.oracle_text or (out_dir / f"{prefix}_oracle.json")
    summary_path = args.summary or (out_dir / f"{prefix}_summary.md")

    arms = manifest["arms"]
    arm_texts = {a["idx"]: load_arm_text(a["text_json"]) for a in arms}
    metrics = {}
    per_ep = {}
    entropies = {}
    for a in arms:
        m, pe = load_result(args.eval_root, a["arm"])
        metrics[a["idx"]] = m
        per_ep[a["idx"]] = pe
        entropies[a["idx"]] = load_entropy(args.eval_root, a["arm"])

    ids = sorted(arm_texts[0])
    selected = {}
    selection = {}
    missing_entropy = 0
    for iid in ids:
        best_idx = 0
        best_score = entropy_value(entropies.get(0), iid, args.entropy_field)
        if best_score is None:
            missing_entropy += 1
            best_score = float("inf")
        for a in arms:
            idx = a["idx"]
            score = entropy_value(entropies.get(idx), iid, args.entropy_field)
            if score is None:
                continue
            if score < best_score:
                best_score = score
                best_idx = idx
        base_score = entropy_value(entropies.get(0), iid, args.entropy_field)
        if best_idx != 0 and base_score is not None:
            if (base_score - best_score) < args.entropy_margin:
                best_idx = 0
        selected[iid] = arm_texts[best_idx][iid]
        selection[iid] = best_idx
    output_text.parent.mkdir(parents=True, exist_ok=True)
    json.dump(selected, open(output_text, "w"), indent=2)

    oracle = {}
    oracle_success = {}
    if any(per_ep.values()):
        eval_success_ids = sorted(set().union(*(set(pe) for pe in per_ep.values() if pe)))
        for iid in ids:
            base_ok = int(per_ep.get(0, {}).get(iid, 0)) if per_ep.get(0) and iid in per_ep.get(0, {}) else 0
            chosen = 0
            best_ok = base_ok
            for a in arms:
                idx = a["idx"]
                pe = per_ep.get(idx)
                if pe is not None and iid in pe and int(pe.get(iid, 0)) > best_ok:
                    chosen = idx
                    best_ok = int(pe.get(iid, 0))
                    break
            oracle[iid] = arm_texts[chosen][iid]
            if iid in eval_success_ids:
                oracle_success[iid] = best_ok
        json.dump(oracle, open(oracle_text, "w"), indent=2)

    selected_metrics = None
    selected_per_ep = None
    if args.selected_arm:
        selected_metrics, selected_per_ep = load_result(args.eval_root, args.selected_arm)

    base_sr = metrics.get(0, {}).get("sr") if metrics.get(0) else None
    lines = [
        "# NavIE IR2R Summary",
        "",
        f"Manifest: `{args.manifest}`",
        f"Selector text: `{output_text}`",
        f"Oracle text: `{oracle_text}`",
        f"Entropy field: `{args.entropy_field}`, margin: `{args.entropy_margin}`",
        "",
        "## Candidate Arms",
        "",
        "| Arm | n | SR | dSR vs c00 | SPL | nDTW |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for a in arms:
        label = f"{a['arm']} ({a['label']})"
        lines.append(metric_row(label, metrics.get(a["idx"]), base_sr))
    if selected_metrics:
        lines.append(metric_row(args.selected_arm + " (entropy selector)", selected_metrics, base_sr))

    base_pe = per_ep.get(0) or {}
    if base_pe and any(per_ep.get(a["idx"]) for a in arms if a["idx"] != 0):
        lines += [
            "",
            "## Paired Candidate Tests",
            "",
            "| Arm | fixed | broke | delta SR | McNemar p | delta SPL | delta nDTW |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        base_m = metrics.get(0) or {}
        for a in arms:
            idx = a["idx"]
            if idx == 0 or not per_ep.get(idx) or not metrics.get(idx):
                continue
            b, c, p, sr_raw, sr_arm = mcnemar(base_pe, per_ep[idx])
            dspl = metric_value(metrics[idx], "spl") - metric_value(base_m, "spl")
            dndtw = metric_value(metrics[idx], "ndtw") - metric_value(base_m, "ndtw")
            lines.append(
                f"| {a['arm']} | {b} | {c} | {sr_arm - sr_raw:+.2f} | "
                f"{p:.4g} | {dspl:+.2f} | {dndtw:+.2f} |"
            )
        if selected_per_ep and selected_metrics:
            b, c, p, sr_raw, sr_arm = mcnemar(base_pe, selected_per_ep)
            dspl = metric_value(selected_metrics, "spl") - metric_value(base_m, "spl")
            dndtw = metric_value(selected_metrics, "ndtw") - metric_value(base_m, "ndtw")
            lines.append(
                f"| {args.selected_arm} | {b} | {c} | {sr_arm - sr_raw:+.2f} | "
                f"{p:.4g} | {dspl:+.2f} | {dndtw:+.2f} |"
            )

    if metrics.get(0) and selected_per_ep:
        b, c, p, sr_raw, sr_sel = mcnemar(base_pe, selected_per_ep)
        lines += [
            "",
            "## Paired Test",
            "",
            f"Entropy selector vs c00 on shared ids: SR {sr_raw:.2f} -> {sr_sel:.2f} "
            f"(delta {sr_sel - sr_raw:+.2f}); fixed {b}, broke {c}, McNemar p={p:.4g}.",
        ]

    if oracle_success:
        n = len(oracle_success)
        osr = 100.0 * sum(oracle_success.values()) / max(1, n)
        dsr = osr - base_sr if base_sr is not None else float("nan")
        lines += [
            "",
            "## Oracle Upper Bound",
            "",
            f"Best-of-candidates per instruction: SR {osr:.2f} over n={n} "
            f"(delta vs c00 {dsr:+.2f}). This uses labels and is headroom only.",
        ]

    dist = Counter(selection.values())
    entropy_ids = [
        iid for iid in ids
        if entropy_value(entropies.get(0), iid, args.entropy_field) is not None
    ]
    entropy_dist = Counter(selection[iid] for iid in entropy_ids)
    lines += [
        "",
        "## Selector Distribution",
        "",
        "All ids: " + " ".join(f"c{idx:02d}:{dist[idx]}" for idx in sorted(dist)),
        "Entropy-evaluated ids: "
        + (" ".join(f"c{idx:02d}:{entropy_dist[idx]}" for idx in sorted(entropy_dist)) if entropy_ids else "none"),
        f"Missing c00 entropy entries: {missing_entropy}",
    ]

    cand = load_json(Path(manifest["candidate_json"]))
    fail = Counter()
    checked = Counter()
    for rec in cand.values():
        for c in rec["candidates"]:
            idx = c["idx"]
            if idx == 0:
                continue
            checked[idx] += 1
            if not c.get("audit", {}).get("passed", False):
                fail[idx] += 1
    if checked:
        lines += [
            "",
            "## Faithfulness Filter",
            "",
            " ".join(f"c{idx:02d}:failed {fail[idx]}/{checked[idx]}" for idx in sorted(checked)),
        ]

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines) + "\n"
    summary_path.write_text(text)
    print(text)
    print(f"wrote selector text: {output_text}")
    print(f"wrote oracle text: {oracle_text}")
    print(f"wrote summary: {summary_path}")


if __name__ == "__main__":
    main()
