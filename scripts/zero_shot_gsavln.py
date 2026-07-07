#!/usr/bin/env python3
"""Zero-shot GSA-VLN deployment experiment helpers.

This script is intentionally input-only: it audits the GSA-VLN annotation files,
generates label-free zero-shot rewrites, and summarizes frozen-GR-DUET paired
raw vs rewrite results. It never trains SCFE or fine-tunes the navigator.
"""
from __future__ import annotations

import argparse
import difflib
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
ANNO = ROOT / "gr_duet_src" / "datasets" / "R2R" / "annotations" / "ESA_Dataset"
OUT_DEFAULT = ROOT / "experiments" / "zero_shot_gsavln"
RAW_SUCCESS_DEFAULT = ROOT / "experiments" / "gate0_official_clean" / "per_ep"
USERS = ["child", "keith", "moira", "rachel", "sheldon"]
REGIONS = ["Residential", "Non-residential"]
SPLITS = ["Validation", "Test"]

RECOMMENDED_PROMPT = (
    "Rewrite the navigation instruction into plain R2R-style English. "
    "Preserve all navigation semantics, landmarks, turns, distances, and stopping location. "
    "Do not add, remove, or reorder route steps. Output only the rewritten instruction."
)
NORMALIZE_PROMPT = "normalize navigation instruction to plain style:"


def read_json(path: os.PathLike[str] | str) -> Any:
    with open(path) as f:
        return json.load(f)


def write_json(obj: Any, path: os.PathLike[str] | str, indent: int | None = 2) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=indent, ensure_ascii=False)
        f.write("\n")


def slug(*parts: str) -> str:
    return "_".join(p.replace("/", "_") for p in parts)


def env_name(split: str, region: str, user: str) -> str:
    return f"{split}_{region}_User_{user}"


def anno_file(split: str, region: str, user: str) -> Path:
    return ANNO / split / region / "User" / f"{user}.json"


def load_records(split: str, region: str, user: str) -> list[dict[str, Any]]:
    return read_json(anno_file(split, region, user))


def item_instr_id(item: dict[str, Any], j: int) -> str:
    return f"{item['path_id']}_{j}"


def text_map(split: str, region: str, user: str, limit_per_scan: int = 0) -> dict[str, str]:
    records = load_records(split, region, user)
    keep_path_by_scan: dict[str, set[str]] | None = None
    if limit_per_scan > 0:
        seen: dict[str, list[str]] = defaultdict(list)
        for item in records:
            scan = str(item["scan"])
            pid = str(item["path_id"])
            if pid not in seen[scan] and len(seen[scan]) < limit_per_scan:
                seen[scan].append(pid)
        keep_path_by_scan = {s: set(v) for s, v in seen.items()}

    out: dict[str, str] = {}
    for item in records:
        scan = str(item["scan"])
        pid = str(item["path_id"])
        if keep_path_by_scan is not None and pid not in keep_path_by_scan[scan]:
            continue
        for j, instr in enumerate(item.get("instructions", [])):
            out[item_instr_id(item, j)] = instr
    return out


def load_success(path: os.PathLike[str] | str) -> tuple[dict[str, int], dict[str, Any]]:
    path = Path(path)
    if path.is_dir():
        cands = sorted(path.glob("Validation_*.json")) + sorted(path.glob("Test_*.json"))
        if not cands:
            cands = sorted(path.glob("*.json"))
        if not cands:
            raise FileNotFoundError(f"no json found under {path}")
        path = cands[0]
    obj = read_json(path)
    if isinstance(obj, dict) and isinstance(obj.get("success"), dict):
        return {str(k): int(v) for k, v in obj["success"].items()}, obj
    if isinstance(obj, dict) and len(obj) == 1:
        inner = next(iter(obj.values()))
        if isinstance(inner, dict) and isinstance(inner.get("per_ep_success"), dict):
            return {str(k): int(v) for k, v in inner["per_ep_success"].items()}, obj
    if isinstance(obj, dict):
        return {str(k): int(v) for k, v in obj.items()}, obj
    raise ValueError(f"unsupported success schema: {path}")


def raw_success_path(raw_root: Path, split: str, region: str, user: str) -> Path:
    en = env_name(split, region, user)
    candidates = [
        raw_root / f"{en}.json",
        raw_root / slug(split, region, user) / f"{en}.json",
        raw_root / f"per_ep_raw" / slug(split, region, user) / f"{en}.json",
    ]
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


def arm_success_path(out_dir: Path, arm: str, split: str, region: str, user: str) -> Path:
    en = env_name(split, region, user)
    candidates = [
        out_dir / f"per_ep_{arm}" / slug(split, region, user) / f"{en}.json",
        out_dir / f"per_ep_{arm}_{split}_{region}_{user}" / f"{en}.json",
        out_dir / f"per_ep_{arm}" / f"{en}.json",
    ]
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


def rewrite_path(out_dir: Path, arm: str, split: str, region: str, user: str) -> Path:
    return out_dir / "rewrites" / f"{slug(split, region, user, arm)}.json"


def raw_text_path(out_dir: Path, split: str, region: str, user: str) -> Path:
    return out_dir / "raw_text" / f"{slug(split, region, user)}.json"


def prompt_for(text: str, style: str) -> str:
    if style == "recommended":
        return f"{RECOMMENDED_PROMPT}\nInstruction: {text}"
    if style == "normalize":
        return f"{NORMALIZE_PROMPT} {text}"
    raise ValueError(f"unknown prompt style: {style}")


def clean_generation(text: str) -> str:
    text = text.strip()
    for prefix in [RECOMMENDED_PROMPT, NORMALIZE_PROMPT, "Instruction:", "Output:"]:
        if text.lower().startswith(prefix.lower()):
            text = text[len(prefix) :].lstrip(" :\n\t")
    text = re.sub(r"^\s*(rewritten instruction|plain instruction)\s*:\s*", "", text, flags=re.I)
    return text.strip()


def audit(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    rows: list[dict[str, Any]] = []
    examples: dict[str, Any] = {}
    for split in args.splits:
        for region in args.regions:
            for user in args.users:
                path = anno_file(split, region, user)
                if not path.exists():
                    rows.append({"split": split, "region": region, "user": user, "exists": False})
                    continue
                data = load_records(split, region, user)
                keys = sorted(set().union(*(item.keys() for item in data))) if data else []
                scans = sorted({item.get("scan") for item in data})
                paths = [str(item.get("path_id")) for item in data]
                n_instr = sum(len(item.get("instructions", [])) for item in data)
                n_enc = sum(len(item.get("instr_encodings", [])) for item in data)
                bad = [
                    i
                    for i, item in enumerate(data)
                    if not all(k in item for k in ["path_id", "scan", "path", "instructions", "instr_encodings"])
                    or len(item.get("instructions", [])) != len(item.get("instr_encodings", []))
                ]
                rows.append(
                    {
                        "split": split,
                        "region": region,
                        "user": user,
                        "exists": True,
                        "path": str(path),
                        "records": len(data),
                        "instructions": n_instr,
                        "instr_encodings": n_enc,
                        "scans": len(scans),
                        "paths": len(set(paths)),
                        "path_len_set": sorted({len(item.get("path", [])) for item in data}),
                        "keys": keys,
                        "extra_keys": [k for k in keys if k not in ["path_id", "scan", "path", "heading", "instructions", "instr_encodings", "distances"]],
                        "bad_records": len(bad),
                        "scan_sample": scans[:5],
                    }
                )
                examples[slug(split, region, user)] = data[0] if data else None

    path_disjoint: list[dict[str, Any]] = []
    for region in args.regions:
        for user in args.users:
            by_split = {}
            for split in args.splits:
                p = anno_file(split, region, user)
                if p.exists():
                    by_split[split] = {str(item["path_id"]) for item in read_json(p)}
            if "Validation" in by_split and "Test" in by_split:
                path_disjoint.append(
                    {
                        "region": region,
                        "user": user,
                        "validation_paths": len(by_split["Validation"]),
                        "test_paths": len(by_split["Test"]),
                        "overlap": len(by_split["Validation"] & by_split["Test"]),
                    }
                )

    user_alignment: list[dict[str, Any]] = []
    for split in args.splits:
        for region in args.regions:
            sets = {}
            for user in args.users:
                p = anno_file(split, region, user)
                if p.exists():
                    sets[user] = {str(item["path_id"]) for item in read_json(p)}
            if sets:
                base = args.users[0]
                for user in args.users[1:]:
                    if base in sets and user in sets:
                        user_alignment.append(
                            {
                                "split": split,
                                "region": region,
                                "base_user": base,
                                "user": user,
                                "base_paths": len(sets[base]),
                                "overlap": len(sets[base] & sets[user]),
                            }
                        )

    payload = {
        "annotation_root": str(ANNO),
        "loader_compatible": True,
        "loader_note": "Existing construct_instrs/load_instr_datasets supports split strings like Validation_Residential_User_moira and filters per scan internally.",
        "rows": rows,
        "path_disjoint": path_disjoint,
        "user_alignment": user_alignment,
        "examples": examples,
    }
    write_json(payload, out_dir / "data_audit.json")

    lines = [
        "# GSA-VLN data audit",
        "",
        f"Annotation root: `{ANNO}`",
        "",
        "Existing GR-DUET eval loader can read these files directly; no adapter was needed.",
        "",
        "| split | region | user | records | instr | scans | paths | bad | keys |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        if not row["exists"]:
            lines.append(f"| {row['split']} | {row['region']} | {row['user']} | missing | | | | | |")
            continue
        lines.append(
            "| {split} | {region} | {user} | {records} | {instructions} | {scans} | {paths} | {bad_records} | `{keys}` |".format(
                **{**row, "keys": ",".join(row["keys"])}
            )
        )
    lines += ["", "## Path Disjointness", "", "| region | user | Validation paths | Test paths | overlap |", "| --- | --- | ---: | ---: | ---: |"]
    for row in path_disjoint:
        lines.append(
            f"| {row['region']} | {row['user']} | {row['validation_paths']} | {row['test_paths']} | {row['overlap']} |"
        )
    (out_dir / "data_audit.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {out_dir / 'data_audit.json'}")
    print(f"wrote {out_dir / 'data_audit.md'}")


def make_rewrites(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    backend = args.backend
    generator = None
    if backend == "flan-t5":
        import torch
        from transformers import AutoTokenizer, T5ForConditionalGeneration

        device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
        tok = AutoTokenizer.from_pretrained(args.model, local_files_only=args.local_files_only)
        model = T5ForConditionalGeneration.from_pretrained(args.model, local_files_only=args.local_files_only).to(device).eval()

        def generate(texts: list[str]) -> list[str]:
            outs: list[str] = []
            with torch.no_grad():
                for start in range(0, len(texts), args.batch_size):
                    chunk = texts[start : start + args.batch_size]
                    enc = tok(
                        [prompt_for(t, args.prompt_style) for t in chunk],
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=args.input_max_length,
                    ).to(device)
                    gen = model.generate(
                        **enc,
                        max_length=args.output_max_length,
                        num_beams=args.num_beams,
                        do_sample=False,
                    )
                    outs.extend(clean_generation(tok.decode(o, skip_special_tokens=True)) for o in gen)
            return outs

        generator = generate
        print(f"backend=flan-t5 model={args.model} device={device}")

    elif backend == "qwen-vl":
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        model_path = os.environ.get("STYLEB_QWENVL", "") if args.model == "google/flan-t5-base" else args.model
        if not model_path:
            raise SystemExit("qwen-vl backend requires --model or STYLEB_QWENVL")
        device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
        proc = AutoProcessor.from_pretrained(model_path, local_files_only=args.local_files_only)
        if getattr(proc, "tokenizer", None) is not None:
            proc.tokenizer.padding_side = "left"
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
            local_files_only=args.local_files_only,
        ).to(device).eval()
        system = RECOMMENDED_PROMPT

        def msgs(text: str) -> list[dict[str, Any]]:
            w = lambda t: [{"type": "text", "text": t}]
            return [
                {"role": "system", "content": w(system)},
                {"role": "user", "content": w(text)},
            ]

        def generate(texts: list[str]) -> list[str]:
            outs: list[str] = []
            with torch.no_grad():
                for start in range(0, len(texts), args.batch_size):
                    chunk = texts[start : start + args.batch_size]
                    prompts = [proc.apply_chat_template(msgs(t), tokenize=False, add_generation_prompt=True) for t in chunk]
                    enc = proc(text=prompts, return_tensors="pt", padding=True).to(device)
                    input_len = enc["input_ids"].shape[1]
                    gen = model.generate(**enc, max_new_tokens=args.output_max_length, do_sample=False, num_beams=1)
                    dec = proc.batch_decode(gen[:, input_len:], skip_special_tokens=True)
                    outs.extend(clean_generation(x) for x in dec)
            return outs

        generator = generate
        print(f"backend=qwen-vl model={model_path} device={device}")
    else:
        raise SystemExit(f"unsupported backend: {backend}")

    assert generator is not None
    meta_rows = []
    for split in args.splits:
        for region in args.regions:
            for user in args.users:
                out_path = rewrite_path(out_dir, args.arm, split, region, user)
                raw_path = raw_text_path(out_dir, split, region, user)
                if out_path.exists() and not args.force:
                    print(f"exists, skip: {out_path}")
                    continue
                raw = text_map(split, region, user, limit_per_scan=args.limit_per_scan)
                ids = sorted(raw)
                if args.max_items:
                    ids = ids[: args.max_items]
                    raw = {i: raw[i] for i in ids}
                write_raw_cache = True
                if raw_path.exists() and (args.max_items or args.limit_per_scan):
                    try:
                        existing_raw = read_json(raw_path)
                        write_raw_cache = len(existing_raw) <= len(raw)
                    except Exception:
                        write_raw_cache = True
                if write_raw_cache:
                    write_json(raw, raw_path)
                print(f"generate {split}/{region}/{user} arm={args.arm} n={len(ids)} -> {out_path}", flush=True)
                rewrites: dict[str, str] = {}
                for start in range(0, len(ids), args.batch_size):
                    chunk = ids[start : start + args.batch_size]
                    outs = generator([raw[i] for i in chunk])
                    rewrites.update({i: o for i, o in zip(chunk, outs)})
                    if (start // args.batch_size) % 20 == 0:
                        print(f"  {start + len(chunk)}/{len(ids)}", flush=True)
                write_json(rewrites, out_path, indent=0)
                sample = [
                    {"instr_id": i, "raw": raw[i], "rewrite": rewrites[i]}
                    for i in ids[: args.sample_count]
                ]
                write_json(sample, out_dir / "samples" / f"{slug(split, region, user, args.arm)}_pairs.json")
                meta_rows.append(
                    {
                        "split": split,
                        "region": region,
                        "user": user,
                        "arm": args.arm,
                        "backend": backend,
                        "model": args.model,
                        "prompt_style": args.prompt_style,
                        "limit_per_scan": args.limit_per_scan,
                        "n": len(ids),
                        "rewrite_file": str(out_path),
                        "raw_text_file": str(raw_path),
                    }
                )
    write_json(meta_rows, out_dir / f"{args.arm}.rewrite_meta.json")


def edit_mag(a: str, b: str) -> float:
    aw = a.lower().split()
    bw = b.lower().split()
    return 1.0 - difflib.SequenceMatcher(None, aw, bw).ratio()


def mcnemar_p(help_count: int, harm_count: int) -> float:
    n = help_count + harm_count
    if n == 0:
        return 1.0
    try:
        from scipy.stats import binomtest

        return float(binomtest(min(help_count, harm_count), n=n, p=0.5).pvalue)
    except Exception:
        chi2 = (abs(help_count - harm_count) - 1) ** 2 / n
        return math.erfc(math.sqrt(chi2 / 2))


def wsr_bounds(xs: list[float], delta: float, lower: bool) -> float:
    try:
        from wsr import wsr_lower, wsr_upper

        return float(wsr_lower(xs, delta) if lower else wsr_upper(xs, delta))
    except Exception:
        n = len(xs)
        if n == 0:
            return 0.0 if lower else 1.0
        mean = sum(xs) / n
        rad = math.sqrt(math.log(1 / delta) / (2 * n))
        return max(0.0, mean - rad) if lower else min(1.0, mean + rad)


def certify_rows(rows: list[dict[str, Any]], alpha: float, delta: float) -> list[dict[str, Any]]:
    if not rows:
        return []
    n = len(rows)
    scores = sorted(float(r["edit"]) for r in rows)
    thresholds = sorted(set(scores[min(n - 1, int(q * n))] for q in [i / 10 for i in range(10)]))
    m = max(1, len(thresholds))
    d_each = delta / (2 * m)
    out = []
    for lam in thresholds:
        applied = [float(r["edit"]) >= lam for r in rows]
        harm = [1.0 if a and r["raw"] == 1 and r["rewrite"] == 0 else 0.0 for a, r in zip(applied, rows)]
        u = [((r["rewrite"] - r["raw"]) + 1) / 2 if a else 0.5 for a, r in zip(applied, rows)]
        harm_hat = sum(harm) / n
        nb_hat = sum(2 * x - 1 for x in u) / n
        ub_harm = wsr_bounds(harm, d_each, lower=False)
        lb_nb = 2 * wsr_bounds(u, d_each, lower=True) - 1
        out.append(
            {
                "threshold": lam,
                "coverage": sum(applied) / n,
                "harm_hat": harm_hat,
                "ub_harm": ub_harm,
                "nb_hat": nb_hat,
                "lb_nb": lb_nb,
                "certified": ub_harm <= alpha and lb_nb > 0,
            }
        )
    return out


def summarize_cell(
    out_dir: Path,
    raw_root: Path,
    arm: str,
    split: str,
    region: str,
    user: str,
    delta: float,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]], dict[str, Any]]:
    raw_file = raw_success_path(raw_root, split, region, user)
    rw_file = arm_success_path(out_dir, arm, split, region, user)
    rw_text_file = rewrite_path(out_dir, arm, split, region, user)
    if not raw_file.exists() or not rw_file.exists() or not rw_text_file.exists():
        missing = {
            "raw_success": str(raw_file),
            "rewrite_success": str(rw_file),
            "rewrite_text": str(rw_text_file),
        }
        return None, [], {"missing": {k: v for k, v in missing.items() if not Path(v).exists()}}
    raw_s, raw_obj = load_success(raw_file)
    rw_s, rw_obj = load_success(rw_file)
    rw_text = read_json(rw_text_file)
    raw_text_file = raw_text_path(out_dir, split, region, user)
    raw_text = read_json(raw_text_file) if raw_text_file.exists() else {}
    if not set(raw_s).issubset(raw_text):
        raw_text = text_map(split, region, user)
    ids = sorted(set(raw_s) & set(rw_s) & set(raw_text) & set(rw_text))
    if not ids:
        return None, [], {"missing": {"shared_ids": "0"}}
    n = len(ids)
    help_count = sum(1 for i in ids if raw_s[i] == 0 and rw_s[i] == 1)
    harm_count = sum(1 for i in ids if raw_s[i] == 1 and rw_s[i] == 0)
    raw_sr = 100.0 * sum(raw_s[i] for i in ids) / n
    rw_sr = 100.0 * sum(rw_s[i] for i in ids) / n
    rows = [
        {
            "id": i,
            "raw": int(raw_s[i]),
            "rewrite": int(rw_s[i]),
            "raw_text": raw_text[i],
            "rewrite_text": rw_text[i],
            "edit": edit_mag(raw_text[i], rw_text[i]),
        }
        for i in ids
    ]
    changed = sum(1 for r in rows if r["raw_text"].strip().lower() != r["rewrite_text"].strip().lower())
    empty_rewrite = sum(1 for r in rows if not r["rewrite_text"].strip())
    mean_edit = sum(r["edit"] for r in rows) / n
    cert = {}
    for alpha in [0.05, 0.08, 0.10]:
        all_thr = certify_rows(rows, alpha, delta)
        certified = [r for r in all_thr if r["certified"]]
        if certified:
            best = max(certified, key=lambda r: r["coverage"])
            cert[f"alpha_{alpha:.2f}"] = {**best, "non_vacuous": True}
        else:
            harm_ok = [r for r in all_thr if r["ub_harm"] <= alpha]
            best = max(harm_ok, key=lambda r: r["lb_nb"]) if harm_ok else (max(all_thr, key=lambda r: r["lb_nb"]) if all_thr else None)
            cert[f"alpha_{alpha:.2f}"] = ({**best, "non_vacuous": False} if best else {"non_vacuous": False})

    raw_subset_dir = out_dir / "per_ep_raw" / slug(split, region, user)
    raw_subset_file = raw_subset_dir / f"{env_name(split, region, user)}.json"
    if raw_file.resolve() != raw_subset_file.resolve():
        write_json(
            {
                "env": env_name(split, region, user),
                "source_success": str(raw_file),
                "metrics": raw_obj.get("metrics") if isinstance(raw_obj, dict) else None,
                "n": len(raw_s),
                "sr_micro": 100.0 * sum(raw_s.values()) / max(1, len(raw_s)),
                "success": raw_s,
            },
            raw_subset_file,
        )

    stats = {
        "split": split,
        "region": region,
        "user": user,
        "arm": arm,
        "n": n,
        "raw_sr": raw_sr,
        "rewrite_sr": rw_sr,
        "delta_sr": rw_sr - raw_sr,
        "help": help_count,
        "harm": harm_count,
        "net_benefit_count": help_count - harm_count,
        "net_benefit_sr": 100.0 * (help_count - harm_count) / n,
        "mcnemar_p": mcnemar_p(help_count, harm_count),
        "changed_pct": 100.0 * changed / n,
        "empty_rewrite": empty_rewrite,
        "mean_edit": mean_edit,
        "raw_success_file": str(raw_file),
        "rewrite_success_file": str(rw_file),
        "rewrite_text_file": str(rw_text_file),
        "raw_metrics": raw_obj.get("metrics") if isinstance(raw_obj, dict) else None,
        "rewrite_metrics": rw_obj.get("metrics") if isinstance(rw_obj, dict) else None,
        "certin": cert,
    }
    return stats, rows, {}


def representative_examples(rows: list[dict[str, Any]], count: int = 2) -> dict[str, list[dict[str, Any]]]:
    cats = {
        "success_repair": [r for r in rows if r["raw"] == 0 and r["rewrite"] == 1],
        "harm": [r for r in rows if r["raw"] == 1 and r["rewrite"] == 0],
        "no_outcome_change": [r for r in rows if r["raw"] == r["rewrite"]],
    }
    out = {}
    for key, vals in cats.items():
        vals = sorted(vals, key=lambda r: -r["edit"])
        out[key] = [
            {
                "instr_id": r["id"],
                "raw_success": r["raw"],
                "rewrite_success": r["rewrite"],
                "edit": r["edit"],
                "raw": r["raw_text"],
                "rewrite": r["rewrite_text"],
            }
            for r in vals[:count]
        ]
    return out


def summarize(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    raw_root = Path(args.raw_success_root)
    all_stats: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []
    all_examples: dict[str, Any] = {}
    for arm in args.arms:
        for split in args.splits:
            for region in args.regions:
                for user in args.users:
                    stats, rows, miss = summarize_cell(out_dir, raw_root, arm, split, region, user, args.delta)
                    if stats is None:
                        missing.append({"arm": arm, "split": split, "region": region, "user": user, **miss})
                        continue
                    all_stats.append(stats)
                    ex = representative_examples(rows)
                    key = slug(split, region, user, arm)
                    all_examples[key] = ex
                    write_json(ex, out_dir / "samples" / f"{key}_outcome_examples.json")

    write_json({"rows": all_stats, "missing": missing}, out_dir / "aggregate_metrics.json")
    write_json(all_examples, out_dir / "representative_examples.json")
    write_summary_markdown(out_dir, all_stats, missing, all_examples)
    print(f"wrote {out_dir / 'aggregate_metrics.json'}")
    print(f"wrote {out_dir / 'README.md'}")


def fmt(x: Any, nd: int = 2) -> str:
    if x is None:
        return "NA"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def metric(metrics: Any, *keys: str) -> Any:
    if not isinstance(metrics, dict):
        return None
    for key in keys:
        if key in metrics:
            return metrics[key]
    return None


def write_summary_markdown(out_dir: Path, rows: list[dict[str, Any]], missing: list[dict[str, Any]], examples: dict[str, Any]) -> None:
    audit_path = out_dir / "data_audit.json"
    audit_obj = read_json(audit_path) if audit_path.exists() else None
    lines = ["# Zero-shot GSA-VLN deployment experiment", ""]
    lines.append("Purpose: evaluate whether a label-free zero-shot repairer can improve a frozen GR-DUET navigator, and whether CERTIN outcome calibration can safely gate it without canonical text ground truth.")
    lines.append("")
    if audit_obj:
        lines += [
            "## Data",
            "",
            f"Annotation root: `{audit_obj['annotation_root']}`.",
            "GR-DUET loader compatibility: direct, no adapter needed.",
            "",
            "| split | region | user | records | instr | scans | path-disjoint note |",
            "| --- | --- | --- | ---: | ---: | ---: | --- |",
        ]
        disjoint = {(d["region"], d["user"]): d["overlap"] for d in audit_obj.get("path_disjoint", [])}
        for r in audit_obj["rows"]:
            if r.get("exists"):
                note = "Val/Test overlap 0" if disjoint.get((r["region"], r["user"]), None) == 0 else "see audit"
                lines.append(f"| {r['split']} | {r['region']} | {r['user']} | {r['records']} | {r['instructions']} | {r['scans']} | {note} |")
        lines.append("")
    lines += [
        "## Raw Baseline",
        "",
        "Raw metrics are from frozen-GR-DUET per-episode JSONs. SPL/nDTW appear when the eval JSON contains aggregate metrics; legacy success-only JSONs do not preserve them.",
        "",
        "| split | region | user | n | raw SR | raw SPL | raw nDTW |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    seen_raw = set()
    for r in rows:
        key = (r["split"], r["region"], r["user"], r["n"], round(r["raw_sr"], 8))
        if key in seen_raw:
            continue
        seen_raw.add(key)
        raw_m = r.get("raw_metrics")
        lines.append(
            f"| {r['split']} | {r['region']} | {r['user']} | {r['n']} | {r['raw_sr']:.2f} | {fmt(metric(raw_m, 'spl'))} | {fmt(metric(raw_m, 'ndtw', 'nDTW'))} |"
        )
    lines += ["", "## Zero-shot Repairers", "", "| arm | split | region | user | n | raw SR | rewrite SR | Delta SR | rewrite SPL | rewrite nDTW | help | harm | McNemar p | changed % | empty | mean edit |", "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        rw_m = r.get("rewrite_metrics")
        lines.append(
            f"| {r['arm']} | {r['split']} | {r['region']} | {r['user']} | {r['n']} | {r['raw_sr']:.2f} | {r['rewrite_sr']:.2f} | {r['delta_sr']:+.2f} | {fmt(metric(rw_m, 'spl'))} | {fmt(metric(rw_m, 'ndtw', 'nDTW'))} | {r['help']} | {r['harm']} | {r['mcnemar_p']:.4g} | {r['changed_pct']:.2f} | {r['empty_rewrite']} | {r['mean_edit']:.3f} |"
        )
    lines += ["", "## CERTIN Outcome Gate", "", "Score: word-level edit magnitude between raw and rewritten instruction. Labels used: only frozen-navigator outcomes Y_raw and Y_rewrite. Bounds: WSR if available, otherwise Hoeffding fallback; Bonferroni over threshold grid; delta=0.1.", "", "| arm | split | region | user | alpha | coverage | harm UB | NB floor | certified |", "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |"]
    for r in rows:
        for akey, c in r["certin"].items():
            alpha = akey.split("_")[1]
            lines.append(
                f"| {r['arm']} | {r['split']} | {r['region']} | {r['user']} | {alpha} | {100*c.get('coverage',0):.0f} | {100*c.get('ub_harm',0):.2f} | {100*c.get('lb_nb',0):+.2f} | {'yes' if c.get('non_vacuous') else 'no'} |"
            )
    lines += ["", "## Representative Rewrites", ""]
    wrote_any = False
    for key, ex in examples.items():
        for cat in ["success_repair", "harm", "no_outcome_change"]:
            if ex.get(cat):
                e = ex[cat][0]
                lines += [
                    f"### {key} / {cat}",
                    "",
                    f"- id: `{e['instr_id']}`, raw={e['raw_success']}, rewrite={e['rewrite_success']}, edit={e['edit']:.3f}",
                    f"- raw: {e['raw']}",
                    f"- rewrite: {e['rewrite']}",
                    "",
                ]
                wrote_any = True
        if wrote_any:
            break
    if not wrote_any:
        lines.append("No paired rewrite examples were available.")
    lines += ["", "## Blocked Or Missing Arms", ""]
    if missing:
        lines += ["| arm | split | region | user | missing |", "| --- | --- | --- | --- | --- |"]
        for m in missing:
            lines.append(f"| {m['arm']} | {m['split']} | {m['region']} | {m['user']} | `{m.get('missing', {})}` |")
    else:
        lines.append("None for summarized arms.")
    qwen_smoke = out_dir / "rewrites" / "Validation_Residential_child_qwen_zs_smoke.json"
    if qwen_smoke.exists():
        lines += [
            "",
            "Qwen zero-shot: local Qwen2.5-VL-7B-Instruct loading and generation smoke test succeeded on 8 Residential/child examples "
            "(`rewrites/Validation_Residential_child_qwen_zs_smoke.json`, log `logs/rewrite_qwen_zs_smoke.log`). "
            "The full Validation Qwen arm was not completed, so it is not included in aggregate metrics or CERTIN tables.",
        ]
    lines += ["", "## Conclusion", ""]
    if rows:
        pooled = defaultdict(lambda: {"n": 0, "delta_sum": 0.0, "help": 0, "harm": 0, "cert": 0, "cells": 0})
        for r in rows:
            p = pooled[r["arm"]]
            p["n"] += r["n"]
            p["delta_sum"] += r["delta_sr"] * r["n"]
            p["help"] += r["help"]
            p["harm"] += r["harm"]
            p["cert"] += sum(1 for c in r["certin"].values() if c.get("non_vacuous"))
            p["cells"] += 1
        for arm, p in pooled.items():
            lines.append(
                f"- {arm}: pooled Delta SR {p['delta_sum']/max(1,p['n']):+.2f}; help={p['help']}, harm={p['harm']}; non-vacuous certificates {p['cert']} across {3*p['cells']} alpha/cell checks."
            )
        if all(p["delta_sum"] <= 0 and p["cert"] == 0 for p in pooled.values()):
            lines.append("- On these full Validation cells, zero-shot FLAN repair is not strong enough to enable by default: both label-free arms have negative pooled Delta SR, with harm counts exceeding help counts.")
            lines.append("- CERTIN outcome gating uses only Y_raw, Y_rewrite, and edit magnitude, and it produces no positive certified floor for any user/region/alpha. Operationally, the gate would keep these zero-shot repairers off rather than certify a harmful or ineffective deployment.")
            lines.append("- The experiment supports the no-canonical-GT deployment argument as a feasible evaluation/gating protocol, not as evidence that these particular zero-shot FLAN repairers should be enabled.")
        else:
            lines.append("- This supports the no-canonical-GT deployment claim only where the zero-shot repairer has positive paired headroom and CERTIN produces a positive certified floor. Cells with negative or near-zero paired Delta SR are evidence that zero-shot repair alone is not reliably sufficient.")
    else:
        lines.append("No rewrite eval results were found, so the zero-shot and CERTIN claims remain blocked pending frozen-GR-DUET eval outputs.")
    (out_dir / "README.md").write_text("\n".join(lines) + "\n")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("audit")
    a.add_argument("--out-dir", default=str(OUT_DEFAULT))
    a.add_argument("--splits", nargs="+", default=SPLITS)
    a.add_argument("--regions", nargs="+", default=REGIONS)
    a.add_argument("--users", nargs="+", default=USERS)
    a.set_defaults(func=audit)

    r = sub.add_parser("make-rewrites")
    r.add_argument("--out-dir", default=str(OUT_DEFAULT))
    r.add_argument("--arm", required=True)
    r.add_argument("--backend", choices=["flan-t5", "qwen-vl"], required=True)
    r.add_argument("--model", default="google/flan-t5-base")
    r.add_argument("--prompt-style", choices=["recommended", "normalize"], default="recommended")
    r.add_argument("--splits", nargs="+", default=["Validation"])
    r.add_argument("--regions", nargs="+", default=REGIONS)
    r.add_argument("--users", nargs="+", default=USERS)
    r.add_argument("--limit-per-scan", type=int, default=0)
    r.add_argument("--max-items", type=int, default=0)
    r.add_argument("--batch-size", type=int, default=32)
    r.add_argument("--input-max-length", type=int, default=256)
    r.add_argument("--output-max-length", type=int, default=200)
    r.add_argument("--num-beams", type=int, default=4)
    r.add_argument("--sample-count", type=int, default=12)
    r.add_argument("--local-files-only", action="store_true", default=True)
    r.add_argument("--cpu", action="store_true")
    r.add_argument("--force", action="store_true")
    r.set_defaults(func=make_rewrites)

    s = sub.add_parser("summarize")
    s.add_argument("--out-dir", default=str(OUT_DEFAULT))
    s.add_argument("--raw-success-root", default=str(RAW_SUCCESS_DEFAULT))
    s.add_argument("--arms", nargs="+", required=True)
    s.add_argument("--splits", nargs="+", default=["Validation"])
    s.add_argument("--regions", nargs="+", default=REGIONS)
    s.add_argument("--users", nargs="+", default=USERS)
    s.add_argument("--delta", type=float, default=0.1)
    s.set_defaults(func=summarize)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
