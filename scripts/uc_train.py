#!/usr/bin/env python3
"""Train GSA-VLN universal converger models.

Examples:
  python scripts/uc_train.py --target moira --mode louo
  python scripts/uc_train.py --target moira --mode fewshot --k 10 --seed 628
  python scripts/uc_train.py --target moira --mode from_scratch --k 10 --seed 628
"""
from __future__ import annotations

import argparse
import os
import random
from pathlib import Path

os.environ.pop("HF_HUB_OFFLINE", None)
os.environ.pop("TRANSFORMERS_OFFLINE", None)

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, T5ForConditionalGeneration

from uc_common import PREFIX, UC_ROOT, USERS, arm_model_dir, ensure_dirs, paired_examples, write_json, write_jsonl


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--target", required=True, choices=USERS)
    p.add_argument("--mode", required=True, choices=["louo", "fewshot", "from_scratch"])
    p.add_argument("--k", type=int, default=0)
    p.add_argument("--seed", type=int, default=627)
    p.add_argument("--model-name", default="google/flan-t5-base")
    p.add_argument("--init-model", default="")
    p.add_argument("--epochs", type=int, default=0, help="0 selects a mode-specific default")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--max-length", type=int, default=200)
    p.add_argument("--force", action="store_true")
    p.add_argument("--tag", default="")
    return p.parse_args()


def default_tag(args: argparse.Namespace) -> str:
    if args.tag:
        return args.tag
    if args.mode == "louo":
        return f"{args.target}_louo_universal"
    if args.mode == "fewshot":
        return f"{args.target}_fewshot_k{args.k}_s{args.seed}"
    return f"{args.target}_from_scratch_k{args.k}_s{args.seed}"


def build_train_rows(args: argparse.Namespace) -> list[dict]:
    rng = random.Random(args.seed)
    if args.mode == "louo":
        train_users = [u for u in USERS if u != args.target]
        pairs = paired_examples(train_users)
        rows = [
            {"source_user": u, "episode_id": eid, "input": styled, "target": canon}
            for u, eid, styled, canon in pairs
        ]
        rng.shuffle(rows)
        return rows

    if args.k <= 0:
        raise ValueError(f"{args.mode}: --k must be positive")
    target_pairs = paired_examples([args.target])
    rng.shuffle(target_pairs)
    selected = target_pairs[: args.k]
    rows = [
        {"source_user": u, "episode_id": eid, "input": styled, "target": canon}
        for u, eid, styled, canon in selected
    ]
    return rows


def main() -> None:
    args = parse_args()
    ensure_dirs()
    tag = default_tag(args)
    out_dir = arm_model_dir(tag)
    if out_dir.exists() and (out_dir / "model.safetensors").exists() and not args.force:
        print(f"model exists, skipping: {out_dir}")
        return

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    rows = build_train_rows(args)
    if not rows:
        raise ValueError("empty training rows")
    data_path = UC_ROOT / "data" / f"{tag}_train.jsonl"
    write_jsonl(rows, data_path)
    write_json(
        {
            "tag": tag,
            "target": args.target,
            "mode": args.mode,
            "k": args.k,
            "seed": args.seed,
            "prefix": PREFIX,
            "n_train": len(rows),
            "train_users": sorted(set(r["source_user"] for r in rows)),
            "train_jsonl": str(data_path),
            "selected_ids": [r["episode_id"] for r in rows if r["source_user"] == args.target],
        },
        UC_ROOT / "data" / f"{tag}_train_meta.json",
    )

    if args.mode == "fewshot":
        init_model = args.init_model or str(arm_model_dir(f"{args.target}_louo_universal"))
        if not Path(init_model).exists():
            raise FileNotFoundError(f"fewshot init model not found: {init_model}")
    elif args.mode == "from_scratch":
        init_model = args.init_model or args.model_name
    else:
        init_model = args.init_model or args.model_name

    epochs = args.epochs
    if epochs <= 0:
        epochs = 10 if args.mode == "louo" else 12

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(
        f"target={args.target} mode={args.mode} tag={tag} seed={args.seed} "
        f"n_train={len(rows)} init={init_model} device={device} epochs={epochs}",
        flush=True,
    )
    tok = AutoTokenizer.from_pretrained(init_model)
    model = T5ForConditionalGeneration.from_pretrained(init_model).to(device).train()

    def collate(batch: list[dict]) -> dict[str, torch.Tensor]:
        src = [PREFIX + row["input"] for row in batch]
        tgt = [row["target"] for row in batch]
        x = tok(src, return_tensors="pt", padding=True, truncation=True, max_length=args.max_length)
        y = tok(text_target=tgt, return_tensors="pt", padding=True, truncation=True, max_length=args.max_length)
        labels = y["input_ids"].clone()
        labels[labels == tok.pad_token_id] = -100
        x["labels"] = labels
        return x

    dl = DataLoader(rows, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = max(1, epochs * len(dl))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total_steps, pct_start=0.05)
    use_autocast = device == "cuda"
    for ep in range(epochs):
        total_loss = 0.0
        for batch in dl:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_autocast):
                loss = model(**batch).loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total_loss += float(loss.item())
        print(f"epoch {ep + 1}/{epochs} loss {total_loss / max(1, len(dl)):.4f}", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    print(f"saved model -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()

