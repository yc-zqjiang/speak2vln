#!/usr/bin/env python3
"""Evaluate frozen Uni-NaVid through a local action server in VLN-CE Habitat."""
import argparse
import base64
import gzip
import io
import json
import math
import os
import sys
import time
import urllib.request
from typing import Dict, List

import numpy as np
from PIL import Image
from tqdm import trange

LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def image_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def load_episode_ids(dataset_file: str, total_chunks: int, chunk_idx: int) -> List[str]:
    with gzip.open(dataset_file, "rt") as f:
        obj = json.load(f)
    ids = [str(ep["episode_id"]) for ep in obj["episodes"]]
    if total_chunks <= 1:
        return ids
    chunk_size = int(np.ceil(len(ids) / float(total_chunks)))
    return ids[chunk_idx * chunk_size : (chunk_idx + 1) * chunk_size]


def post_json(url: str, obj: Dict, timeout: int = 300) -> Dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(obj).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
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
    raise TimeoutError("Uni-NaVid action server did not become healthy")


def clean_metrics(metrics: Dict) -> Dict:
    out = {}
    for key, value in metrics.items():
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, (int, float)):
            value = float(value)
            if math.isfinite(value):
                out[key] = value
        elif isinstance(value, (str, bool)):
            out[key] = value
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--navid-vlnce-root", default="/home/kj/GSA_family/contribution3/third_party/NaVid-VLN-CE")
    parser.add_argument("--config", default="VLN_CE/vlnce_baselines/config/r2r_baselines/uninavid_r2r.yaml")
    parser.add_argument("--split", default="val_unseen")
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--scenes-dir", default="/home/kj/GSA_family/contribution3/third_party/VLN-CE/data/scene_datasets")
    parser.add_argument("--output", required=True)
    parser.add_argument("--action-url", default="http://127.0.0.1:8865/act")
    parser.add_argument("--health-url", default="http://127.0.0.1:8865/health")
    parser.add_argument("--total-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--episode-count", type=int, default=-1)
    parser.add_argument("--sim-gpu-id", type=int, default=0)
    args = parser.parse_args()

    habitat_root = os.path.join(os.path.dirname(os.path.abspath(args.navid_vlnce_root)), "habitat-lab-v0.1.7")
    if os.path.isdir(habitat_root):
        sys.path.insert(0, habitat_root)
    sys.path.insert(0, args.navid_vlnce_root)
    os.chdir(args.navid_vlnce_root)

    import VLN_CE  # noqa: F401
    from habitat import Env
    from habitat.datasets import make_dataset
    from VLN_CE.vlnce_baselines.config.default import get_config

    dataset_file = os.path.join(args.dataset_root, args.split, "{}.json.gz".format(args.split))
    gt_file = os.path.join(args.dataset_root, args.split, "{}_gt.json.gz".format(args.split))
    if not os.path.isfile(dataset_file):
        raise FileNotFoundError(dataset_file)
    if not os.path.isfile(gt_file):
        raise FileNotFoundError(gt_file)
    if args.total_chunks < 1:
        raise ValueError("--total-chunks must be >= 1")
    if args.chunk_idx < 0 or args.chunk_idx >= args.total_chunks:
        raise ValueError("--chunk-idx must be in [0, total_chunks)")
    episode_ids = load_episode_ids(dataset_file, args.total_chunks, args.chunk_idx)
    if args.episode_count > -1:
        episode_ids = episode_ids[: args.episode_count]

    config = get_config(args.config)
    config.defrost()
    config.TASK_CONFIG.DATASET.DATA_PATH = os.path.join(args.dataset_root, "{split}", "{split}.json.gz")
    config.TASK_CONFIG.TASK.NDTW.GT_PATH = os.path.join(args.dataset_root, "{split}", "{split}_gt.json.gz")
    config.TASK_CONFIG.DATASET.SCENES_DIR = args.scenes_dir
    config.TASK_CONFIG.DATASET.SPLIT = args.split
    config.TASK_CONFIG.TASK.NDTW.SPLIT = args.split
    config.TASK_CONFIG.SIMULATOR.HABITAT_SIM_V0.GPU_DEVICE_ID = args.sim_gpu_id
    config.TASK_CONFIG.DATASET.EPISODES_ALLOWED = episode_ids
    config.TASK_CONFIG.ENVIRONMENT.ITERATOR_OPTIONS.SHUFFLE = False
    config.TASK_CONFIG.ENVIRONMENT.ITERATOR_OPTIONS.MAX_SCENE_REPEAT_STEPS = -1
    config.freeze()

    dataset = make_dataset(id_dataset=config.TASK_CONFIG.DATASET.TYPE, config=config.TASK_CONFIG.DATASET)
    episodes_by_id = {str(ep.episode_id): ep for ep in dataset.episodes}
    missing_ids = [eid for eid in episode_ids if eid not in episodes_by_id]
    if missing_ids:
        raise RuntimeError(
            "Dataset is missing {} requested episode ids, first missing: {}".format(
                len(missing_ids), missing_ids[:5]
            )
        )

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    partial_output = args.output + ".partial"
    stats_episodes = {}
    if os.path.isfile(partial_output):
        with open(partial_output) as f:
            stats_episodes = json.load(f)
        stats_episodes = {str(k): v for k, v in stats_episodes.items()}

    pending_ids = [eid for eid in episode_ids if eid not in stats_episodes]
    dataset.episodes = [episodes_by_id[eid] for eid in pending_ids]

    if not pending_ids:
        tmp_output = args.output + ".tmp"
        with open(tmp_output, "w") as f:
            json.dump(stats_episodes, f, indent=2)
        os.replace(tmp_output, args.output)
        if os.path.isfile(partial_output):
            os.remove(partial_output)
        print("wrote {} episodes -> {}".format(len(stats_episodes), args.output))
        return

    wait_for_server(args.health_url)

    env = Env(config.TASK_CONFIG, dataset)
    target_keys = {"distance_to_goal", "success", "spl", "path_length", "oracle_success", "ndtw", "steps_taken"}
    early_stop_rotation = config.EVAL.EARLY_STOP_ROTATION
    early_stop_steps = config.EVAL.EARLY_STOP_STEPS

    for _ in trange(len(env.episodes), desc="uninavid-{}-{}".format(args.split, args.chunk_idx)):
        obs = env.reset()
        iter_step = 0
        continuous_rotation_count = 0
        last_dtg = 999.0
        while not env.episode_over:
            info = env.get_metrics()
            if info["distance_to_goal"] != last_dtg:
                last_dtg = info["distance_to_goal"]
                continuous_rotation_count = 0
            else:
                continuous_rotation_count += 1

            episode = env.current_episode
            rgb = Image.fromarray(np.uint8(obs["rgb"])).convert("RGB")
            result = post_json(
                args.action_url,
                {
                    "episode_id": episode.episode_id,
                    "instruction": obs["instruction"]["text"],
                    "image": image_to_b64(rgb),
                },
            )
            action = {"action": int(result.get("action", 1))}
            if continuous_rotation_count > early_stop_rotation or iter_step > early_stop_steps:
                action = {"action": 0}
            iter_step += 1
            obs = env.step(action)

        info = env.get_metrics()
        result_dict = {k: info[k] for k in target_keys if k in info}
        result_dict["id"] = env.current_episode.episode_id
        stats_episodes[str(env.current_episode.episode_id)] = clean_metrics(result_dict)
        tmp_partial = partial_output + ".tmp"
        with open(tmp_partial, "w") as f:
            json.dump(stats_episodes, f, indent=2)
        os.replace(tmp_partial, partial_output)

    env.close()
    tmp_output = args.output + ".tmp"
    with open(tmp_output, "w") as f:
        json.dump(stats_episodes, f, indent=2)
    os.replace(tmp_output, args.output)
    if os.path.isfile(partial_output):
        os.remove(partial_output)
    print("wrote {} episodes -> {}".format(len(stats_episodes), args.output))


if __name__ == "__main__":
    main()
