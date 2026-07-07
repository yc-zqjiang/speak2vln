#!/usr/bin/env python3
"""Download the official Uni-NaVid checkpoint subfolder from Hugging Face."""
import argparse
import os
import sys


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default="Jzzhang/Uni-NaVid")
    parser.add_argument("--subfolder", default="uninavid-7b-full-224-video-fps-1-grid-2")
    parser.add_argument("--local-dir", default="/home/kj/datasets/uninavid/uninavid-7b-full-224-video-fps-1-grid-2")
    parser.add_argument("--max-workers", type=int, default=4)
    args = parser.parse_args()

    try:
        from huggingface_hub import snapshot_download
    except Exception as exc:
        raise SystemExit("Install huggingface_hub first: {}".format(exc)) from exc

    os.makedirs(args.local_dir, exist_ok=True)
    try:
        path = snapshot_download(
            repo_id=args.repo_id,
            repo_type="model",
            allow_patterns=["{}/*".format(args.subfolder)],
            local_dir=os.path.dirname(args.local_dir),
            resume_download=True,
            max_workers=args.max_workers,
        )
    except Exception as exc:
        message = str(exc)
        if "SOCKS proxy" in message and "socksio" in message:
            print("Hugging Face download is using a SOCKS proxy but socksio is missing.", file=sys.stderr)
            print("Run: python -m pip install socksio", file=sys.stderr)
        raise

    print(os.path.join(path, args.subfolder))


if __name__ == "__main__":
    main()
