#!/usr/bin/env python3
"""Download the official NaVILA R2R checkpoint from Hugging Face."""
import argparse
import os
import sys


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default="a8cheng/navila-llama3-8b-8f")
    parser.add_argument("--local-dir", default="/home/kj/datasets/navila/navila-llama3-8b-8f")
    parser.add_argument("--max-workers", type=int, default=4)
    args = parser.parse_args()

    try:
        from huggingface_hub import snapshot_download
    except Exception as exc:
        raise SystemExit(f"Install huggingface_hub first: {exc}") from exc

    os.makedirs(args.local_dir, exist_ok=True)
    try:
        path = snapshot_download(
            repo_id=args.repo_id,
            repo_type="model",
            local_dir=args.local_dir,
            resume_download=True,
            max_workers=args.max_workers,
        )
    except Exception as exc:
        message = str(exc)
        if "SOCKS proxy" in message and "socksio" in message:
            print("Hugging Face download is using a SOCKS proxy but socksio is missing.", file=sys.stderr)
            print("Run: python -m pip install socksio", file=sys.stderr)
        raise

    print(path)


if __name__ == "__main__":
    main()
