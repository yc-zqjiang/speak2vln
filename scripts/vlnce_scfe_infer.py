#!/usr/bin/env python3
"""Run the trained SCFE rewriter on a VLN-CE text map.

Input is a JSON `{episode_id: styled_instruction}`. Output has the same keys and
SCFE-rewritten instructions, ready for `vlnce_prepare_dataset.py --text-map`.
"""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer, T5ForConditionalGeneration


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-text-map", required=True)
    parser.add_argument("--output-text-map", required=True)
    parser.add_argument(
        "--model-dir",
        default="/home/kj/GSA_family/contribution2/experiments/exp3/rewriter_moira_all_s627",
    )
    parser.add_argument("--prefix", default="normalize navigation instruction to plain style: ")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=200)
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = parser.parse_args()

    text = json.load(open(args.input_text_map))
    ids = sorted(text)
    out_path = Path(args.output_text_map)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    print(f"SCFE rewriter={args.model_dir} input={len(ids)} device={device}")
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    model = T5ForConditionalGeneration.from_pretrained(args.model_dir).to(device).eval()

    generated = {}
    with torch.no_grad():
        for start in range(0, len(ids), args.batch_size):
            chunk = ids[start : start + args.batch_size]
            enc = tok(
                [args.prefix + text[i] for i in chunk],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=args.max_length,
            ).to(device)
            seq = model.generate(
                **enc,
                max_length=args.max_length,
                num_beams=args.num_beams,
            )
            for key, value in zip(chunk, seq):
                generated[key] = tok.decode(value, skip_special_tokens=True)
            if start == 0 or start + args.batch_size >= len(ids):
                print(f"  {min(start + args.batch_size, len(ids))}/{len(ids)}")

    json.dump(generated, open(out_path, "w"), indent=2)
    print(f"wrote {out_path} ({len(generated)})")
    for key in ids[:3]:
        print("STYLED:", text[key][:120])
        print("SCFE  :", generated[key][:120])


if __name__ == "__main__":
    main()
