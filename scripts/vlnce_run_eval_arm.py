#!/usr/bin/env python3
"""Run one VLN-CE eval arm and stop cleanly once the result JSON is complete.

Habitat-Lab v0.1.7 can leave multiprocessing helpers alive after the result file
has been written on this machine. This wrapper treats the official result JSON
as the completion signal, then terminates the runner process if needed.
"""
import argparse
import gzip
import json
import os
import signal
import subprocess
import time
from pathlib import Path


def prepend_pythonpath(env: dict, path: Path) -> None:
    if not path.exists():
        return
    current = env.get("PYTHONPATH", "")
    parts = [str(path)]
    if current:
        parts.append(current)
    env["PYTHONPATH"] = os.pathsep.join(parts)


def count_dataset_episodes(dataset_path: str, split: str) -> int:
    path = Path(dataset_path.format(split=split))
    with gzip.open(path, "rt") as f:
        return len(json.load(f)["episodes"])


def completed(result_file: Path, expected: int) -> bool:
    if not result_file.exists():
        return False
    try:
        data = json.load(open(result_file))
    except Exception:
        return False
    episodes = data.get("_episodes", {})
    return isinstance(episodes, dict) and len(episodes) >= expected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vlnce-root", required=True)
    parser.add_argument("--vlnce-python", default="/home/kj/anaconda3/envs/vlnce/bin/python")
    parser.add_argument("--config", default="vlnce_baselines/config/r2r_baselines/cma_pm_da_aug_tune.yaml")
    parser.add_argument("--split", default="val_unseen")
    parser.add_argument("--dataset-path", required=True)
    parser.add_argument("--gt-path", required=True)
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--ckpt-dir", default="data/checkpoints/cma_pm_da_aug_tune")
    parser.add_argument("--simulator-gpu-ids", default="[0,1,2,3]")
    parser.add_argument("--num-environments", default="1", help="envs per GPU in VLN-CE")
    parser.add_argument("--torch-gpu-id", default="0")
    parser.add_argument("--episode-count", type=int, default=-1)
    parser.add_argument("--poll-seconds", type=float, default=20.0)
    parser.add_argument("--log-file", default="")
    args = parser.parse_args()

    expected = (
        count_dataset_episodes(args.dataset_path, args.split)
        if args.episode_count < 0
        else args.episode_count
    )
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    result_file = results_dir / f"stats_ckpt_0_{args.split}.json"
    if result_file.exists():
        result_file.unlink()

    cmd = [
        args.vlnce_python,
        "run.py",
        "--exp-config",
        args.config,
        "--run-type",
        "eval",
        "EVAL.SPLIT",
        args.split,
        "EVAL.EPISODE_COUNT",
        str(args.episode_count),
        "EVAL.SAVE_RESULTS",
        "True",
        "SIMULATOR_GPU_IDS",
        args.simulator_gpu_ids,
        "TORCH_GPU_ID",
        args.torch_gpu_id,
        "NUM_ENVIRONMENTS",
        args.num_environments,
        "EVAL_CKPT_PATH_DIR",
        args.ckpt_dir,
        "RESULTS_DIR",
        str(results_dir),
        "TASK_CONFIG.DATASET.DATA_PATH",
        args.dataset_path,
        "TASK_CONFIG.TASK.NDTW.GT_PATH",
        args.gt_path,
    ]
    env = os.environ.copy()
    env.setdefault("MAGNUM_LOG", "quiet")
    env.setdefault("HABITAT_SIM_LOG", "quiet")
    prepend_pythonpath(env, Path(args.vlnce_root).resolve().parent / "habitat-lab-v0.1.7")

    log_path = Path(args.log_file) if args.log_file else results_dir / "eval.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("running:", " ".join(cmd))
    print("expected episodes:", expected)
    print("result:", result_file)
    print("log:", log_path)

    with open(log_path, "w") as log:
        proc = subprocess.Popen(
            cmd,
            cwd=args.vlnce_root,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            while True:
                if completed(result_file, expected):
                    print(f"result complete: {result_file}")
                    if proc.poll() is None:
                        os.killpg(proc.pid, signal.SIGTERM)
                        try:
                            proc.wait(timeout=15)
                        except subprocess.TimeoutExpired:
                            os.killpg(proc.pid, signal.SIGKILL)
                            proc.wait()
                    return
                code = proc.poll()
                if code is not None:
                    if completed(result_file, expected):
                        print(f"result complete after process exit: {result_file}")
                        return
                    raise SystemExit(f"VLN-CE eval exited before complete result: {code}")
                time.sleep(args.poll_seconds)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)


if __name__ == "__main__":
    main()
