#!/usr/bin/env python3
"""Build a VLN-CE R2R dataset variant with replaced instructions.

The official VLN-CE R2R baselines consume `instruction_tokens`, not only
`instruction_text`, so this script rewrites both fields. It intentionally avoids
importing Habitat and mirrors Habitat v0.1.7's VocabDict tokenization.

Example:
  python scripts/vlnce_prepare_dataset.py \
    --src-root /path/VLN-CE/data/datasets/R2R_VLNCE_v1-3_preprocessed \
    --dst-root /path/VLN-CE/data/datasets/R2R_VLNCE_v1-3_preprocessed_scfe \
    --split val_unseen \
    --text-map experiments/vlnce_scfe/val_unseen_scfe.json
"""
import argparse
import gzip
import json
import os
import re
import shutil
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


SENTENCE_SPLIT_REGEX = re.compile(r"([^\w-]+)")


def tokenize(sentence: str) -> List[str]:
    """Habitat v0.1.7 tokenization from habitat.datasets.utils.tokenize."""
    sentence = sentence.lower()
    for token in ("'s",):
        sentence = sentence.replace(token, " " + token)
    for token in (",", "?"):
        sentence = sentence.replace(token, "")
    tokens = SENTENCE_SPLIT_REGEX.split(sentence)
    return [t.strip() for t in tokens if t.strip()]


class VocabDict:
    UNK_TOKEN = "<unk>"

    def __init__(self, word_list: Iterable[str]):
        self.word_list = list(word_list)
        if self.UNK_TOKEN not in self.word_list:
            self.word_list = [self.UNK_TOKEN] + self.word_list
        self.word2idx = {w: i for i, w in enumerate(self.word_list)}
        self.unk_index = self.word2idx.get(self.UNK_TOKEN)

    def encode(self, sentence: str, max_tokens: int) -> List[int]:
        ids = [self.word2idx.get(tok, self.unk_index) for tok in tokenize(sentence)]
        if max_tokens > 0:
            ids = ids[:max_tokens]
            ids.extend([self.word2idx.get("<pad>", 0)] * (max_tokens - len(ids)))
        return ids


def load_json_gz(path: Path) -> Dict:
    with gzip.open(path, "rt") as f:
        return json.load(f)


def write_json_gz(path: Path, obj: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        json.dump(obj, f, separators=(",", ":"))


def load_text_map(path: Optional[str]) -> Dict[str, str]:
    if not path:
        return {}
    obj = json.load(open(path))
    out = {}
    for key, value in obj.items():
        if isinstance(value, str):
            out[str(key)] = value
        elif isinstance(value, dict):
            for field in ("instruction_text", "instruction", "text", "rewrite", "scfe", "styled"):
                if field in value:
                    out[str(key)] = str(value[field])
                    break
            else:
                raise ValueError(f"text-map value for {key!r} has no known text field")
        else:
            raise ValueError(f"text-map value for {key!r} must be a string or dict")
    return out


def episode_keys(ep: Dict, mode: str) -> List[str]:
    instr = ep.get("instruction") or {}
    candidates = []
    if isinstance(instr, dict):
        candidates.append(instr.get("instruction_id"))
    candidates.extend([ep.get("episode_id"), ep.get("trajectory_id")])
    candidates = [str(x) for x in candidates if x is not None]
    if mode == "auto":
        return candidates
    selected = {
        "instruction_id": str(instr.get("instruction_id")) if isinstance(instr, dict) and instr.get("instruction_id") is not None else None,
        "episode_id": str(ep.get("episode_id")) if ep.get("episode_id") is not None else None,
        "trajectory_id": str(ep.get("trajectory_id")) if ep.get("trajectory_id") is not None else None,
    }[mode]
    return [selected] if selected is not None else []


def get_text(ep: Dict) -> str:
    instr = ep.get("instruction") or {}
    if not isinstance(instr, dict) or "instruction_text" not in instr:
        raise ValueError(f"episode {ep.get('episode_id')} has no instruction.instruction_text")
    return instr["instruction_text"]


def rewrite_dataset(
    src_file: Path,
    dst_file: Path,
    text_map: Dict[str, str],
    id_key: str,
    max_tokens: int,
    retokenize_all: bool,
    require_all: bool,
    episode_limit: int,
) -> Tuple[int, int, Dict[str, str], Dict[str, str]]:
    blob = load_json_gz(src_file)
    if episode_limit > 0:
        blob["episodes"] = blob["episodes"][:episode_limit]
    vocab = VocabDict(blob["instruction_vocab"]["word_list"])
    clean_text = {}
    applied_text = {}
    replaced = 0

    for ep in blob["episodes"]:
        keys = episode_keys(ep, id_key)
        if not keys:
            raise ValueError(f"episode {ep.get('episode_id')} has no id for mode {id_key}")
        primary_key = keys[0]
        old_text = get_text(ep)
        clean_text[primary_key] = old_text

        new_text = None
        for key in keys:
            if key in text_map:
                new_text = text_map[key]
                break
        if new_text is None:
            if require_all and text_map:
                raise KeyError(f"no replacement text for episode {ep.get('episode_id')} keys={keys}")
            new_text = old_text
        elif new_text != old_text:
            replaced += 1

        applied_text[primary_key] = new_text
        if text_map or retokenize_all:
            ep["instruction"]["instruction_text"] = new_text
            ep["instruction"]["instruction_tokens"] = vocab.encode(new_text, max_tokens)

    write_json_gz(dst_file, blob)
    return len(blob["episodes"]), replaced, clean_text, applied_text


def copy_gt(src_root: Path, dst_root: Path, split: str) -> Optional[Path]:
    src_gt = src_root / split / f"{split}_gt.json.gz"
    if not src_gt.exists():
        return None
    dst_gt = dst_root / split / f"{split}_gt.json.gz"
    dst_gt.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_gt, dst_gt)
    return dst_gt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src-root", required=True, help="R2R_VLNCE_v1-3_preprocessed root")
    parser.add_argument("--dst-root", required=True, help="output dataset root")
    parser.add_argument("--split", default="val_unseen")
    parser.add_argument("--text-map", default="", help="JSON {episode_id/instruction_id: new text}")
    parser.add_argument(
        "--id-key",
        choices=["auto", "instruction_id", "episode_id", "trajectory_id"],
        default="auto",
        help="key used for dumped maps; replacement lookup tries all keys in auto mode",
    )
    parser.add_argument("--max-tokens", type=int, default=200, help="0 disables truncation and padding")
    parser.add_argument("--require-all", action="store_true", help="fail if any episode lacks replacement")
    parser.add_argument("--retokenize-all", action="store_true", help="also re-tokenize unchanged episodes")
    parser.add_argument("--episode-limit", type=int, default=0, help="optional prefix episode subset for paired smoke tests")
    parser.add_argument("--dump-clean-text", default="", help="write source text map")
    parser.add_argument("--dump-applied-text", default="", help="write final text map")
    args = parser.parse_args()

    src_root = Path(args.src_root)
    dst_root = Path(args.dst_root)
    src_file = src_root / args.split / f"{args.split}.json.gz"
    dst_file = dst_root / args.split / f"{args.split}.json.gz"
    if not src_file.exists():
        raise FileNotFoundError(src_file)

    n, replaced, clean_text, applied_text = rewrite_dataset(
        src_file=src_file,
        dst_file=dst_file,
        text_map=load_text_map(args.text_map),
        id_key=args.id_key,
        max_tokens=args.max_tokens,
        retokenize_all=args.retokenize_all,
        require_all=args.require_all,
        episode_limit=args.episode_limit,
    )
    gt_path = copy_gt(src_root, dst_root, args.split)

    for out_path, payload in (
        (args.dump_clean_text, clean_text),
        (args.dump_applied_text, applied_text),
    ):
        if out_path:
            out = Path(out_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            json.dump(payload, open(out, "w"), indent=2)

    print(f"wrote {dst_file}: episodes={n}, replaced={replaced}, text_map={bool(args.text_map)}")
    if gt_path:
        print(f"copied {gt_path}")
    if args.dump_clean_text:
        print(f"clean text map: {args.dump_clean_text}")
    if args.dump_applied_text:
        print(f"applied text map: {args.dump_applied_text}")


if __name__ == "__main__":
    main()
