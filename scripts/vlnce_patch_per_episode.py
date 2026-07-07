#!/usr/bin/env python3
"""Patch an official VLN-CE checkout to save per-episode eval stats.

Official VLN-CE eval stores only aggregate metrics. For paired raw/styled/SCFE
tests, patch the checkout once:

  python scripts/vlnce_patch_per_episode.py --vlnce-root /path/to/VLN-CE

The patch is small and idempotent. It changes eval result JSONs from
`{"success": ..., "spl": ...}` to `{"success": ..., "spl": ..., "_episodes": ...}`.
"""
import argparse
from pathlib import Path


OLD = """        if config.EVAL.SAVE_RESULTS:
            with open(fname, "w") as f:
                json.dump(aggregated_stats, f, indent=4)
"""

NEW = """        if config.EVAL.SAVE_RESULTS:
            result_blob = dict(aggregated_stats)
            result_blob["_episodes"] = stats_episodes
            with open(fname, "w") as f:
                json.dump(result_blob, f, indent=4)
"""

OLD_SELF = """        if self.config.EVAL.SAVE_RESULTS:
            with open(fname, "w") as f:
                json.dump(aggregated_stats, f, indent=4)
"""

NEW_SELF = """        if self.config.EVAL.SAVE_RESULTS:
            result_blob = dict(aggregated_stats)
            result_blob["_episodes"] = stats_episodes
            with open(fname, "w") as f:
                json.dump(result_blob, f, indent=4)
"""


def patch_file(path: Path) -> bool:
    text = path.read_text()
    if 'result_blob["_episodes"] = stats_episodes' in text:
        print(f"already patched: {path}")
        return False
    if OLD in text:
        path.write_text(text.replace(OLD, NEW, 1))
    elif OLD_SELF in text:
        path.write_text(text.replace(OLD_SELF, NEW_SELF, 1))
    else:
        raise RuntimeError(f"expected eval-save block not found in {path}")
    print(f"patched: {path}")
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vlnce-root", required=True)
    args = parser.parse_args()

    root = Path(args.vlnce_root)
    targets = [
        root / "vlnce_baselines" / "common" / "base_il_trainer.py",
        root / "vlnce_baselines" / "ddppo_waypoint_trainer.py",
    ]
    changed = 0
    for path in targets:
        if path.exists():
            changed += int(patch_file(path))
    if changed:
        print("per-episode stats will be written on future eval runs")


if __name__ == "__main__":
    main()
