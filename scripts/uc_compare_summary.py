#!/usr/bin/env python3
"""Build summary tables for the GSA-VLN universal converger experiment."""
from __future__ import annotations

import argparse
import math
import re
import statistics as st
from pathlib import Path

from uc_common import (
    BASELINES,
    DUET_STYLE_ZS,
    UC_ROOT,
    USERS,
    arm_per_ep_dir,
    arm_rewrite_file,
    changed_ratio,
    drop_rates,
    existing_validation_dir,
    glob_tags,
    heldout_raw_text,
    paired_stats,
    read_json,
    styled_baseline_dir,
    write_json,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(UC_ROOT / "reports" / "gsa_vln_summary.md"))
    return p.parse_args()


def fmt(x: float) -> str:
    return f"{x:.2f}"


def pval(x: float) -> str:
    return f"{x:.4g}"


def row_for(user: str, arm: str, pe_dir: Path, rewrite: Path | None) -> dict | None:
    if not existing_validation_dir(pe_dir):
        return None
    stats = paired_stats(styled_baseline_dir(user), pe_dir)
    raw_text = heldout_raw_text(user)
    changed = dir_drop = ord_drop = None
    if rewrite and rewrite.exists():
        arm_text = read_json(rewrite)
        changed = changed_ratio(raw_text, arm_text, stats["ids"])
        dir_drop, ord_drop = drop_rates(raw_text, arm_text, stats["ids"])
    return {
        "user": user,
        "arm": arm,
        "n": stats["n"],
        "styled_sr": stats["styled_sr"],
        "arm_sr": stats["arm_sr"],
        "delta": stats["delta"],
        "fixed": stats["fixed"],
        "broke": stats["broke"],
        "p": stats["mcnemar_p"],
        "changed": changed,
        "dir_drop": dir_drop,
        "ord_drop": ord_drop,
    }


def mean_or_blank(vals: list[float]) -> str:
    vals = [v for v in vals if v is not None]
    return "" if not vals else fmt(st.mean(vals))


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    out = []
    out.append("| " + " | ".join(headers) + " |")
    out.append("| " + " | ".join(["---"] * len(headers)) + " |")
    out.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(out)


def collect_rows() -> list[dict]:
    rows: list[dict] = []
    for user in USERS:
        rows.append(
            row_for(
                user,
                "zero_shot_prompt",
                DUET_STYLE_ZS / f"per_ep_canon_{user}_generic_zs",
                BASELINES / f"Residential_{user}_generic_zs.json",
            )
        )
        rows.append(row_for(user, "universal_converger", arm_per_ep_dir(f"{user}_louo_universal"), arm_rewrite_file(f"{user}_louo_universal")))
        rows.append(row_for(user, "unpaired_rerank", arm_per_ep_dir(f"{user}_unpaired_rerank"), arm_rewrite_file(f"{user}_unpaired_rerank")))
        for tag in glob_tags(f"{user}_fewshot_k*_s*.json"):
            m = re.match(rf"{user}_fewshot_k(\d+)_s(\d+)$", tag)
            if m:
                rows.append(row_for(user, f"fewshot_k{m.group(1)}_s{m.group(2)}", arm_per_ep_dir(tag), arm_rewrite_file(tag)))
        for tag in glob_tags(f"{user}_from_scratch_k*_s*.json"):
            m = re.match(rf"{user}_from_scratch_k(\d+)_s(\d+)$", tag)
            if m:
                rows.append(row_for(user, f"from_scratch_k{m.group(1)}_s{m.group(2)}", arm_per_ep_dir(tag), arm_rewrite_file(tag)))
    return [r for r in rows if r is not None]


def detailed_table(rows: list[dict]) -> str:
    body = []
    for r in rows:
        body.append(
            [
                r["user"],
                r["arm"],
                str(r["n"]),
                fmt(r["styled_sr"]),
                fmt(r["arm_sr"]),
                f"{r['delta']:+.2f}",
                str(r["fixed"]),
                str(r["broke"]),
                pval(r["p"]),
                "" if r["changed"] is None else fmt(r["changed"]),
                "" if r["dir_drop"] is None else fmt(r["dir_drop"]),
                "" if r["ord_drop"] is None else fmt(r["ord_drop"]),
            ]
        )
    return md_table(
        ["user", "arm", "n", "styled SR", "arm SR", "delta", "fixed", "broke", "p", "changed", "dir drop", "ord drop"],
        body,
    )


def fewshot_scaling(rows: list[dict]) -> str:
    by_key = {(r["user"], r["arm"]): r for r in rows}
    body = []
    pooled = {}
    ks = [1, 5, 10, 20, 50]
    for user in USERS:
        uni = by_key.get((user, "universal_converger"))
        uni_delta = uni["delta"] if uni else None
        for k in ks:
            fs = [r["delta"] for r in rows if r["user"] == user and re.match(rf"fewshot_k{k}_s\d+$", r["arm"])]
            sc = [r["delta"] for r in rows if r["user"] == user and re.match(rf"from_scratch_k{k}_s\d+$", r["arm"])]
            if not fs and not sc:
                continue
            pooled.setdefault(k, {"uni": [], "fs": [], "sc": []})
            if uni_delta is not None:
                pooled[k]["uni"].append(uni_delta)
            pooled[k]["fs"].extend(fs)
            pooled[k]["sc"].extend(sc)
            body.append(
                [
                    user,
                    str(k),
                    "" if uni_delta is None else f"{uni_delta:+.2f}",
                    "" if not fs else f"{st.mean(fs):+.2f}",
                    "" if not sc else f"{st.mean(sc):+.2f}",
                ]
            )
    for k in ks:
        if k not in pooled:
            continue
        body.append(
            [
                "POOLED",
                str(k),
                "" if not pooled[k]["uni"] else f"{st.mean(pooled[k]['uni']):+.2f}",
                "" if not pooled[k]["fs"] else f"{st.mean(pooled[k]['fs']):+.2f}",
                "" if not pooled[k]["sc"] else f"{st.mean(pooled[k]['sc']):+.2f}",
            ]
        )
    return md_table(["user", "k", "universal no-adapt delta", "universal+k delta", "from-scratch-k delta"], body)


def unpaired_table(rows: list[dict]) -> str:
    body = []
    for r in rows:
        if not r["arm"].startswith("unpaired"):
            continue
        body.append(
            [
                r["user"],
                r["arm"],
                "no",
                f"{r['delta']:+.2f}",
                "" if r["dir_drop"] is None else fmt(r["dir_drop"]),
                "" if r["ord_drop"] is None else fmt(r["ord_drop"]),
            ]
        )
    return md_table(["user", "method", "needs canonical labels", "delta SR", "dir drop", "ord drop"], body)


def pooled_rows(rows: list[dict]) -> list[dict]:
    pooled = []
    for arm in sorted(set(r["arm"] for r in rows)):
        rs = [r for r in rows if r["arm"] == arm]
        if len(rs) < 2:
            continue
        total_n = sum(r["n"] for r in rs)
        fixed = sum(r["fixed"] for r in rs)
        broke = sum(r["broke"] for r in rs)
        discordant = fixed + broke
        chi2 = (abs(fixed - broke) - 1) ** 2 / discordant if discordant else 0.0
        p = math.erfc(math.sqrt(chi2 / 2)) if discordant else 1.0
        pooled.append(
            {
                "user": "POOLED",
                "arm": arm,
                "n": total_n,
                "styled_sr": sum(r["styled_sr"] * r["n"] for r in rs) / total_n,
                "arm_sr": sum(r["arm_sr"] * r["n"] for r in rs) / total_n,
                "delta": sum(r["delta"] * r["n"] for r in rs) / total_n,
                "fixed": fixed,
                "broke": broke,
                "p": p,
                "changed": None,
                "dir_drop": None,
                "ord_drop": None,
            }
        )
    return pooled


def main() -> None:
    args = parse_args()
    rows = collect_rows()
    rows_with_pooled = rows + pooled_rows(rows)
    out = [
        "# GSA-VLN universal converger summary",
        "",
        "All rows compare against the styled baseline `experiments/duet_style/per_ep_canon_<user>_raw`.",
        "Navigator setting for new arms is official `gsa_r2r_grduet_finetuned.pt` with `NO_MEMORY=1`.",
        "Zero-shot rows reuse `experiments/duet_style_zs` as the control.",
        "",
        "## Table 1: Styled Baseline Vs Converger Arms",
        "",
        detailed_table(rows_with_pooled),
        "",
        "## Table 2: Few-Shot Scaling",
        "",
        fewshot_scaling(rows),
        "",
        "## Table 3: Weak / Unpaired Adaptation",
        "",
        unpaired_table(rows),
        "",
    ]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(out))
    write_json(rows, UC_ROOT / "reports" / "gsa_vln_summary.rows.json")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
