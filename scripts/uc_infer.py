#!/usr/bin/env python3
"""Generate held-out rewrites for a trained universal converger arm."""
from __future__ import annotations

import argparse
import os

os.environ.pop("HF_HUB_OFFLINE", None)
os.environ.pop("TRANSFORMERS_OFFLINE", None)

import torch
from transformers import AutoTokenizer, T5ForConditionalGeneration

from uc_common import PREFIX, UC_ROOT, USERS, arm_model_dir, arm_rewrite_file, ensure_dirs, heldout_raw_text, write_json


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--target", required=True, choices=USERS)
    p.add_argument("--tag", required=True, help="arm tag, e.g. moira_louo_universal")
    p.add_argument("--model", default="", help="override model path; defaults to experiments/.../models/<tag>")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--max-length", type=int, default=200)
    p.add_argument("--num-beams", type=int, default=4)
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def clean_generation(text: str) -> str:
    text = text.strip()
    if text.lower().startswith(PREFIX.strip().lower()):
        text = text[len(PREFIX.strip()) :].lstrip(" :")
    return text.strip()


def main() -> None:
    args = parse_args()
    ensure_dirs()
    out_path = arm_rewrite_file(args.tag)
    if out_path.exists() and not args.force:
        print(f"rewrite exists, skipping: {out_path}")
        return

    model_path = args.model or str(arm_model_dir(args.tag))
    raw = heldout_raw_text(args.target)
    ids = sorted(raw)
    if len(ids) != 600:
        raise ValueError(f"{args.target}: expected 600 held-out ids, got {len(ids)}")
    write_json(raw, UC_ROOT / "raw" / f"{args.target}_heldout_raw.json")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"target={args.target} tag={args.tag} ids={len(ids)} model={model_path} device={device}", flush=True)
    tok = AutoTokenizer.from_pretrained(model_path)
    model = T5ForConditionalGeneration.from_pretrained(model_path).to(device).eval()

    gen: dict[str, str] = {}
    with torch.no_grad():
        for start in range(0, len(ids), args.batch_size):
            chunk = ids[start : start + args.batch_size]
            inputs = [PREFIX + raw[eid] for eid in chunk]
            enc = tok(inputs, return_tensors="pt", padding=True, truncation=True, max_length=args.max_length).to(device)
            out = model.generate(
                **enc,
                max_length=args.max_length,
                num_beams=args.num_beams,
                early_stopping=True,
            )
            for eid, seq in zip(chunk, out):
                gen[eid] = clean_generation(tok.decode(seq, skip_special_tokens=True))

    if set(gen) != set(ids):
        raise AssertionError(f"generated id mismatch: generated={len(gen)} expected={len(ids)}")
    write_json(gen, out_path)
    write_json(
        {
            "target": args.target,
            "tag": args.tag,
            "model": model_path,
            "rewrite": str(out_path),
            "ids_source": str(UC_ROOT / "raw" / f"{args.target}_heldout_raw.json"),
            "n": len(gen),
            "prefix": PREFIX,
            "num_beams": args.num_beams,
        },
        UC_ROOT / "rewrites" / f"{args.tag}.meta.json",
    )
    print(f"wrote {out_path} ({len(gen)})", flush=True)
    for eid in ids[:3]:
        print(f"ID  : {eid}")
        print(f"RAW : {raw[eid][:140]}")
        print(f"GEN : {gen[eid][:140]}")


if __name__ == "__main__":
    main()

