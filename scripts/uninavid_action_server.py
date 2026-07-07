#!/usr/bin/env python3
"""HTTP action server for frozen Uni-NaVid inference.

The server owns the Uni-NaVid model state, including online token-merge caches
and pending action queues. A legacy Habitat evaluator can POST the current RGB
frame, instruction, and episode id to this server while running in a separate
Python environment.
"""
import argparse
import base64
import gc
import io
import json
import os
import string
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image


ACTION_TO_ID = {
    "stop": 0,
    "forward": 1,
    "left": 2,
    "right": 3,
}


def decode_image(payload: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(payload))).convert("RGB")


def normalize_action_token(token: str) -> str:
    return token.strip().strip(string.punctuation).lower()


class UniNaVidActor:
    def __init__(
        self,
        uninavid_root: str,
        checkpoint: str,
        workdir: str,
        temperature: float,
        max_new_tokens: int,
    ):
        os.chdir(workdir)
        sys.path.insert(0, uninavid_root)

        from uninavid.constants import (
            DEFAULT_IMAGE_TOKEN,
            DEFAULT_IM_END_TOKEN,
            DEFAULT_IM_START_TOKEN,
            IMAGE_TOKEN_INDEX,
        )
        from uninavid.conversation import SeparatorStyle, conv_templates
        from uninavid.mm_utils import KeywordsStoppingCriteria, get_model_name_from_path, tokenizer_image_token
        from uninavid.model.builder import load_pretrained_model

        self.DEFAULT_IMAGE_TOKEN = DEFAULT_IMAGE_TOKEN
        self.DEFAULT_IM_START_TOKEN = DEFAULT_IM_START_TOKEN
        self.DEFAULT_IM_END_TOKEN = DEFAULT_IM_END_TOKEN
        self.IMAGE_TOKEN_INDEX = IMAGE_TOKEN_INDEX
        self.SeparatorStyle = SeparatorStyle
        self.conv_templates = conv_templates
        self.KeywordsStoppingCriteria = KeywordsStoppingCriteria
        self.get_model_name_from_path = get_model_name_from_path
        self.tokenizer_image_token = tokenizer_image_token
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.conv_mode = "vicuna_v1"

        model_name = get_model_name_from_path(checkpoint)
        self.tokenizer, self.model, self.image_processor, self.context_len = load_pretrained_model(
            checkpoint, None, model_name
        )
        if self.image_processor is None:
            raise RuntimeError("Uni-NaVid image_processor is None; check mm_vision_tower and EVA-CLIP path")
        self.model.eval()

        self.prompt_template = (
            "Imagine you are a robot programmed for navigation tasks. You have been given a video "
            "of historical observations and an image of the current observation <image>. Your assigned "
            "task is: '{}'. Analyze this series of images to determine your next four actions. The "
            "predicted action should be one of the following: forward, left, right, or stop."
        )
        self.current_episode_id: Optional[str] = None
        self.rgb_list: List[np.ndarray] = []
        self.pending_action_list: List[int] = []
        self.last_output = ""
        self.reset()

    def reset(self) -> None:
        self.rgb_list = []
        self.pending_action_list = []
        self.last_output = ""
        self.model.config.run_type = "eval"
        self.model.get_model().initialize_online_inference_nav_feat_cache()
        self.model.get_model().new_frames = 0
        self.release_unused_cuda()

    def release_unused_cuda(self) -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def process_images(self) -> List[torch.Tensor]:
        batch_image = np.asarray(self.rgb_list)
        self.model.get_model().new_frames = len(self.rgb_list)
        video = self.image_processor.preprocess(batch_image, return_tensors="pt")["pixel_values"].half().cuda()
        self.rgb_list = []
        return [video]

    def predict_inference(self, prompt: str) -> str:
        question = prompt.replace(self.DEFAULT_IMAGE_TOKEN, "").replace("\n", "")
        qs = prompt

        video_start = self.tokenizer("<video_special>", return_tensors="pt").input_ids[0][1:].cuda()
        video_end = self.tokenizer("</video_special>", return_tensors="pt").input_ids[0][1:].cuda()
        image_start = self.tokenizer("<image_special>", return_tensors="pt").input_ids[0][1:].cuda()
        image_end = self.tokenizer("</image_special>", return_tensors="pt").input_ids[0][1:].cuda()
        navigation = self.tokenizer("[Navigation]", return_tensors="pt").input_ids[0][1:].cuda()
        image_separator = self.tokenizer("<image_sep>", return_tensors="pt").input_ids[0][1:].cuda()

        if self.model.config.mm_use_im_start_end:
            qs = self.DEFAULT_IM_START_TOKEN + self.DEFAULT_IMAGE_TOKEN + self.DEFAULT_IM_END_TOKEN + "\n" + qs.replace(
                "<image>", ""
            )
        else:
            qs = self.DEFAULT_IMAGE_TOKEN + "\n" + qs.replace("<image>", "")

        conv = self.conv_templates[self.conv_mode].copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        full_prompt = conv.get_prompt()

        token_prompt = self.tokenizer_image_token(
            full_prompt, self.tokenizer, self.IMAGE_TOKEN_INDEX, return_tensors="pt"
        ).cuda()
        indices_to_replace = torch.where(token_prompt == -200)[0]
        pieces = []
        while indices_to_replace.numel() > 0:
            idx = indices_to_replace[0]
            pieces.append(token_prompt[:idx])
            pieces.append(video_start)
            pieces.append(image_separator)
            pieces.append(token_prompt[idx : idx + 1])
            pieces.append(video_end)
            pieces.append(image_start)
            pieces.append(image_end)
            pieces.append(navigation)
            token_prompt = token_prompt[idx + 1 :]
            indices_to_replace = torch.where(token_prompt == -200)[0]
        if token_prompt.numel() > 0:
            pieces.append(token_prompt)
        input_ids = torch.cat(pieces, dim=0).unsqueeze(0)

        stop_str = conv.sep if conv.sep_style != self.SeparatorStyle.TWO else conv.sep2
        stopping_criteria = self.KeywordsStoppingCriteria([stop_str], self.tokenizer, input_ids)
        imgs = self.process_images()

        with torch.inference_mode():
            self.model.update_prompt([[question]])
            output_ids = self.model.generate(
                input_ids,
                images=imgs,
                do_sample=True,
                temperature=self.temperature,
                max_new_tokens=self.max_new_tokens,
                use_cache=True,
                stopping_criteria=[stopping_criteria],
            )

        input_token_len = input_ids.shape[1]
        outputs = self.tokenizer.batch_decode(output_ids[:, input_token_len:], skip_special_tokens=True)[0].strip()
        if outputs.endswith(stop_str):
            outputs = outputs[: -len(stop_str)].strip()
        self.release_unused_cuda()
        return outputs

    def queue_actions_from_text(self, text: str) -> None:
        for raw_token in text.split():
            token = normalize_action_token(raw_token)
            if token not in ACTION_TO_ID:
                raise ValueError("Unexpected Uni-NaVid action token {!r} in output {!r}".format(raw_token, text))
            self.pending_action_list.append(ACTION_TO_ID[token])
            if len(self.pending_action_list) == 2:
                break
        if not self.pending_action_list:
            raise ValueError("No Uni-NaVid action found in output {!r}".format(text))

    def act(self, episode_id: str, instruction: str, image: Image.Image) -> Dict:
        if self.current_episode_id != episode_id:
            self.current_episode_id = episode_id
            self.reset()

        self.rgb_list.append(np.asarray(image))
        if not self.pending_action_list:
            output = self.predict_inference(self.prompt_template.format(instruction))
            self.last_output = output
            self.queue_actions_from_text(output)

        action = self.pending_action_list.pop(0)
        return {"action": action, "text": self.last_output, "pending": len(self.pending_action_list)}


def make_handler(actor: UniNaVidActor):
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
                self._send(200, {"ok": True, "context_len": actor.context_len})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            try:
                if self.path == "/reset":
                    actor.current_episode_id = None
                    actor.reset()
                    self._send(200, {"ok": True})
                    return
                if self.path != "/act":
                    self._send(404, {"error": "not found"})
                    return
                obj = json.loads(self.rfile.read(length).decode("utf-8"))
                result = actor.act(
                    episode_id=str(obj["episode_id"]),
                    instruction=str(obj["instruction"]),
                    image=decode_image(obj["image"]),
                )
                self._send(200, result)
            except Exception as exc:
                self._send(500, {"error": repr(exc)})

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--uninavid-root", default="/home/kj/GSA_family/contribution3/third_party/Uni-NaVid")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--workdir", default="/home/kj/GSA_family/contribution3/third_party/Uni-NaVid")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8865)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    args = parser.parse_args()

    actor = UniNaVidActor(
        uninavid_root=args.uninavid_root,
        checkpoint=args.checkpoint,
        workdir=args.workdir,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(actor))
    print("Uni-NaVid action server listening on http://{}:{}".format(args.host, args.port), flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
