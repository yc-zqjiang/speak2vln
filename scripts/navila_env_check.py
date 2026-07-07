#!/usr/bin/env python3
"""Check whether the current Python environment can run NaVILA evaluation."""
import argparse
import importlib
import os
import sys


def check_import(name: str) -> bool:
    try:
        mod = importlib.import_module(name)
    except Exception as exc:
        print(f"[FAIL] import {name}: {exc}")
        return False
    version = getattr(mod, "__version__", "ok")
    print(f"[ OK ] import {name}: {version}")
    return True


def check_path(label: str, path: str, is_dir: bool = True) -> bool:
    exists = os.path.isdir(path) if is_dir else os.path.isfile(path)
    status = " OK " if exists else "FAIL"
    print(f"[{status}] {label}: {path}")
    return exists


def check_checkpoint_shards(path: str) -> bool:
    required = (
        "llm/model-00001-of-00004.safetensors",
        "llm/model-00002-of-00004.safetensors",
        "llm/model-00003-of-00004.safetensors",
        "llm/model-00004-of-00004.safetensors",
        "mm_projector/model.safetensors",
        "vision_tower/model.safetensors",
    )
    ok = True
    for rel in required:
        ok = check_path(f"checkpoint shard {rel}", os.path.join(path, rel), is_dir=False) and ok
    return ok


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--navila-root", default="/home/kj/GSA_family/contribution3/third_party/NaVILA")
    parser.add_argument("--ckpt-path", default="/home/kj/datasets/navila/navila-llama3-8b-8f")
    parser.add_argument("--dataset-root", default="/home/kj/GSA_family/contribution3/experiments/vlnce_scfe/R2R_VLNCE_raw")
    parser.add_argument("--split", default="val_unseen")
    parser.add_argument("--scenes-dir", default="/home/kj/GSA_family/contribution3/third_party/VLN-CE/data/scene_datasets")
    args = parser.parse_args()

    sys.path.insert(0, args.navila_root)
    sys.path.insert(0, os.path.join(args.navila_root, "evaluation"))

    print(f"python: {sys.executable}")
    print(f"version: {sys.version.split()[0]}")

    ok = True
    for module in (
        "torch",
        "transformers",
        "habitat",
        "habitat_sim",
        "habitat_baselines",
        "vlnce_baselines",
        "habitat_extensions",
        "llava",
    ):
        ok = check_import(module) and ok

    ok = check_path("NaVILA root", args.navila_root) and ok
    ok = check_path("NaVILA evaluation", os.path.join(args.navila_root, "evaluation")) and ok
    ckpt_ok = check_path("checkpoint", args.ckpt_path)
    if ckpt_ok:
        ckpt_ok = check_checkpoint_shards(args.ckpt_path)
    ok = ckpt_ok and ok
    ok = check_path("scene datasets", args.scenes_dir) and ok
    ok = check_path("dataset", os.path.join(args.dataset_root, args.split, f"{args.split}.json.gz"), is_dir=False) and ok
    ok = check_path("GT", os.path.join(args.dataset_root, args.split, f"{args.split}_gt.json.gz"), is_dir=False) and ok

    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
