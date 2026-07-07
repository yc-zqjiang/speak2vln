#!/usr/bin/env python3
"""Small HTTP action server for NaVILA inference.

Run this in a modern CUDA/PyTorch environment that can import NaVILA's `llava`
package. The Habitat evaluator can run in a separate legacy environment and
POST RGB history + instruction here.
"""
import argparse
import base64
import io
import json
import os
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, List

import numpy as np
import torch
from PIL import Image


def sample_and_pad_images(images: List[Image.Image], num_frames: int, width: int = 512, height: int = 512):
    frames = list(images)
    while len(frames) < num_frames:
        frames.insert(0, Image.new("RGB", (width, height), color=(0, 0, 0)))
    if len(frames) > num_frames:
        latest_frame = frames[-1]
        sampled_indices = np.linspace(0, len(frames) - 1, num=num_frames - 1, endpoint=False, dtype=int)
        frames = [frames[i] for i in sampled_indices] + [latest_frame]
    return frames


def parse_navila_action(text: str) -> Dict:
    patterns = {
        0: re.compile(r"\bstop\b", re.IGNORECASE),
        1: re.compile(r"\bis move forward\b", re.IGNORECASE),
        2: re.compile(r"\bis turn left\b", re.IGNORECASE),
        3: re.compile(r"\bis turn right\b", re.IGNORECASE),
    }
    action = None
    for key, pattern in patterns.items():
        if pattern.search(text):
            action = key
            break
    if action is None:
        action = 1

    distance_cm = 25
    degree = 15
    if action == 1:
        match = re.search(r"move forward (\d+) cm", text, re.IGNORECASE)
        if match:
            distance_cm = int(match.group(1))
        if distance_cm % 25 != 0:
            distance_cm = min([25, 50, 75], key=lambda x: abs(x - distance_cm))
    elif action == 2:
        match = re.search(r"turn left (\d+) degree", text, re.IGNORECASE)
        if match:
            degree = int(match.group(1))
        if degree % 15 != 0:
            degree = min([15, 30, 45], key=lambda x: abs(x - degree))
    elif action == 3:
        match = re.search(r"turn right (\d+) degree", text, re.IGNORECASE)
        if match:
            degree = int(match.group(1))
        if degree % 15 != 0:
            degree = min([15, 30, 45], key=lambda x: abs(x - degree))

    return {"action": action, "distance_cm": distance_cm, "degree": degree}


class NaVILAActor:
    def __init__(self, navila_root: str, checkpoint: str, conv_type: str):
        sys.path.insert(0, navila_root)
        from llava.constants import IMAGE_TOKEN_INDEX
        from llava.conversation import SeparatorStyle, conv_templates
        from llava.mm_utils import KeywordsStoppingCriteria, process_images, tokenizer_image_token
        from llava.model.builder import load_pretrained_model

        self.IMAGE_TOKEN_INDEX = IMAGE_TOKEN_INDEX
        self.SeparatorStyle = SeparatorStyle
        self.conv_templates = conv_templates
        self.KeywordsStoppingCriteria = KeywordsStoppingCriteria
        self.process_images = process_images
        self.tokenizer_image_token = tokenizer_image_token
        self.conv_type = conv_type

        model_name = os.path.basename(os.path.normpath(checkpoint))
        tokenizer, model, image_processor, _ = load_pretrained_model(checkpoint, model_name)
        self.tokenizer = tokenizer
        self.model = model.cuda().eval()
        self.image_processor = image_processor
        self.num_frames = int(getattr(model.config, "num_video_frames", 8))

    def act(self, instruction: str, images: List[Image.Image]) -> Dict:
        frames = sample_and_pad_images(images, self.num_frames)
        interleaved_images = "<image>\n" * (len(frames) - 1)
        question = (
            f"Imagine you are a robot programmed for navigation tasks. You have been given a video "
            f'of historical observations {interleaved_images}, and current observation <image>\n. '
            f'Your assigned task is: "{instruction}" '
            f"Analyze this series of images to decide your next action, which could be turning left or right by a specific "
            f"degree, moving forward a certain distance, or stop if the task is completed."
        )

        conv = self.conv_templates[self.conv_type].copy()
        conv.append_message(conv.roles[0], question)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        images_tensor = self.process_images(frames, self.image_processor, self.model.config).to(
            self.model.device, dtype=torch.float16
        )
        input_ids = (
            self.tokenizer_image_token(prompt, self.tokenizer, self.IMAGE_TOKEN_INDEX, return_tensors="pt")
            .unsqueeze(0)
            .cuda()
        )

        stop_str = conv.sep if conv.sep_style != self.SeparatorStyle.TWO else conv.sep2
        stopping_criteria = self.KeywordsStoppingCriteria([stop_str], self.tokenizer, input_ids)
        with torch.inference_mode():
            output_ids = self.model.generate(
                input_ids,
                images=images_tensor.half().cuda(),
                do_sample=False,
                temperature=0.0,
                max_new_tokens=32,
                use_cache=True,
                stopping_criteria=[stopping_criteria],
                pad_token_id=self.tokenizer.eos_token_id,
            )

        output = self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
        if output.endswith(stop_str):
            output = output[: -len(stop_str)].strip()
        parsed = parse_navila_action(output)
        parsed["text"] = output
        return parsed


def decode_image(payload: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(payload))).convert("RGB")


def make_handler(actor: NaVILAActor):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _send(self, code: int, obj: Dict):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._send(200, {"ok": True, "num_frames": actor.num_frames})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/act":
                self._send(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            try:
                obj = json.loads(self.rfile.read(length).decode("utf-8"))
                instruction = str(obj["instruction"])
                images = [decode_image(x) for x in obj["images"]]
                result = actor.act(instruction, images)
                self._send(200, result)
            except Exception as exc:
                self._send(500, {"error": repr(exc)})

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--navila-root", default="/home/kj/GSA_family/contribution2/third_party/NaVILA")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--conv-type", default="llama_3")
    args = parser.parse_args()

    actor = NaVILAActor(args.navila_root, args.checkpoint, args.conv_type)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(actor))
    print(f"NaVILA action server listening on http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
