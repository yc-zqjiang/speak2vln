#!/usr/bin/env python3
"""Evaluate NaVILA actions in a legacy VLN-CE Habitat environment.

This process runs in the Python 3.6 `vlnce` environment. It keeps Habitat-Sim in
the known-working VLN-CE stack and delegates VLA inference to
`navila_action_server.py`.
"""
import argparse
import base64
import gzip
import io
import json
import os
import sys
import time
import urllib.request
from typing import Dict, List

import numpy as np
from PIL import Image
from tqdm import tqdm

LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def image_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def load_episode_ids(dataset_file: str, total_chunks: int, chunk_idx: int) -> List[str]:
    with gzip.open(dataset_file, "rt") as f:
        obj = json.load(f)
    ids = [str(ep["episode_id"]) for ep in obj["episodes"]]
    if total_chunks <= 1:
        return ids
    chunk_size = int(np.ceil(len(ids) / float(total_chunks)))
    return ids[chunk_idx * chunk_size : (chunk_idx + 1) * chunk_size]


def post_action(url: str, instruction: str, frames: List[Image.Image], timeout: int = 300) -> Dict:
    body = json.dumps(
        {
            "instruction": instruction,
            "images": [image_to_b64(frame) for frame in frames],
        }
    ).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with LOCAL_OPENER.open(req, timeout=timeout) as resp:
        result = json.loads(resp.read().decode("utf-8"))
    if "error" in result:
        raise RuntimeError(result["error"])
    return result


def wait_for_server(health_url: str, timeout: int = 1800) -> None:
    start = time.time()
    while time.time() - start < timeout:
        try:
            with LOCAL_OPENER.open(health_url, timeout=5) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(2)
    raise TimeoutError("NaVILA action server did not become healthy")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vlnce-root", default="/home/kj/GSA_family/contribution2/third_party/VLN-CE")
    parser.add_argument("--config", default="vlnce_baselines/config/r2r_baselines/cma_pm_da_aug_tune.yaml")
    parser.add_argument("--split", default="val_unseen")
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--scenes-dir", default="/home/kj/GSA_family/contribution2/third_party/VLN-CE/data/scene_datasets")
    parser.add_argument("--output", required=True)
    parser.add_argument("--action-url", default="http://127.0.0.1:8765/act")
    parser.add_argument("--health-url", default="http://127.0.0.1:8765/health")
    parser.add_argument("--total-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--episode-count", type=int, default=-1)
    parser.add_argument("--sim-gpu-id", type=int, default=0)
    parser.add_argument("--max-history", type=int, default=64)
    args = parser.parse_args()

    sys.path.insert(0, args.vlnce_root)
    os.chdir(args.vlnce_root)

    import habitat_extensions  # noqa: F401
    import vlnce_baselines  # noqa: F401
    from habitat_baselines.common.baseline_registry import baseline_registry
    from vlnce_baselines.common.env_utils import construct_envs_auto_reset_false
    from vlnce_baselines.config.default import get_config

    dataset_file = os.path.join(args.dataset_root, args.split, "{}.json.gz".format(args.split))
    gt_file = os.path.join(args.dataset_root, args.split, "{}_gt.json.gz".format(args.split))
    episode_ids = load_episode_ids(dataset_file, args.total_chunks, args.chunk_idx)
    if args.episode_count > -1:
        episode_ids = episode_ids[: args.episode_count]

    config = get_config(
        args.config,
        [
            "TASK_CONFIG.DATASET.DATA_PATH",
            os.path.join(args.dataset_root, "{split}", "{split}.json.gz"),
            "TASK_CONFIG.TASK.NDTW.GT_PATH",
            os.path.join(args.dataset_root, "{split}", "{split}_gt.json.gz"),
            "TASK_CONFIG.DATASET.SCENES_DIR",
            args.scenes_dir,
            "EVAL.SPLIT",
            args.split,
            "EVAL.EPISODE_COUNT",
            str(len(episode_ids)),
            "NUM_ENVIRONMENTS",
            "1",
            "SIMULATOR_GPU_IDS",
            "[{}]".format(args.sim_gpu_id),
            "VIDEO_OPTION",
            "[]",
        ],
    )
    config.defrost()
    config.TASK_CONFIG.DATASET.EPISODES_ALLOWED = episode_ids
    config.TASK_CONFIG.DATASET.SPLIT = args.split
    config.TASK_CONFIG.TASK.NDTW.SPLIT = args.split
    config.TASK_CONFIG.ENVIRONMENT.ITERATOR_OPTIONS.SHUFFLE = False
    config.TASK_CONFIG.ENVIRONMENT.ITERATOR_OPTIONS.MAX_SCENE_REPEAT_STEPS = -1
    config.freeze()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    wait_for_server(args.health_url)

    env_class = baseline_registry.get_env(config.ENV_NAME)
    envs = construct_envs_auto_reset_false(config, env_class)
    observations = envs.reset()
    stats_episodes = {}
    past_rgbs = [[] for _ in range(envs.num_envs)]
    queue_actions = []

    assert envs.num_envs == 1
    pbar = tqdm(total=len(episode_ids))
    while envs.num_envs > 0 and len(stats_episodes) < len(episode_ids):
        current_episodes = envs.current_episodes()
        curr_rgb = Image.fromarray(np.uint8(observations[0]["rgb"])).convert("RGB")

        if queue_actions:
            action = queue_actions.pop(0)
            outputs = envs.step([action])
        else:
            history = (past_rgbs[0] + [curr_rgb])[-args.max_history :]
            instruction = current_episodes[0].instruction.instruction_text
            result = post_action(args.action_url, instruction, history)
            action = int(result.get("action", 1))

            if action == 1:
                distance = int(result.get("distance_cm", 25))
                outputs = envs.step([1])
                queue_actions.extend([1] * max(0, int(distance // 25) - 1))
            elif action == 2:
                degree = int(result.get("degree", 15))
                outputs = envs.step([2])
                queue_actions.extend([2] * max(0, int(degree // 15) - 1))
            elif action == 3:
                degree = int(result.get("degree", 15))
                outputs = envs.step([3])
                queue_actions.extend([3] * max(0, int(degree // 15) - 1))
            else:
                outputs = envs.step([0])

        observations, _, dones, infos = [list(x) for x in zip(*outputs)]

        past_rgbs[0].append(curr_rgb)
        if len(past_rgbs[0]) > args.max_history:
            past_rgbs[0] = past_rgbs[0][-args.max_history :]

        if dones[0]:
            ep_id = current_episodes[0].episode_id
            stats_episodes[ep_id] = infos[0]
            queue_actions = []
            past_rgbs[0] = []
            pbar.update()
            if len(stats_episodes) >= len(episode_ids):
                break
            observations[0] = envs.reset_at(0)[0]

    pbar.close()
    envs.close()
    with open(args.output, "w") as f:
        json.dump(stats_episodes, f, indent=2)
    print("wrote {} episodes -> {}".format(len(stats_episodes), args.output))


if __name__ == "__main__":
    main()
