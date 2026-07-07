#!/usr/bin/env python3
"""Controlled SPATIAL-COGNITION reframing of navigation instructions with Qwen2.5-VL (ace0_5090 env;
a DIFFERENT model family than any repairer, denting invertibility). Produces the reference-frame axis
the synthetic personas lack. FRAME in {survey, landmark, route_canon}. Path is preserved by instruction;
faithfulness is established post-hoc by recovery-to-parity (route_canon must recover the survey SR drop).

  STYLEB_QWENVL=<snapshot> FRAME=survey IN_TEXT=<id->text json> OUT=<out json> [MAX=0] [TEMP=0.6] \
    CUDA_VISIBLE_DEVICES=0 python scripts/gen_refframe.py   # run in ace0_5090
"""
import os, sys, json
os.environ.setdefault('HF_HUB_OFFLINE', '1'); os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

QWENVL = os.environ['STYLEB_QWENVL']
FRAME = os.environ.get('FRAME', 'survey')
IN_TEXT = os.environ['IN_TEXT']
OUT = os.environ['OUT']
MAXN = int(os.environ.get('MAX', '0'))
TEMP = float(os.environ.get('TEMP', '0.6'))
BS = int(os.environ.get('BS', '16'))

SYS = {
 'survey':
   "You rewrite indoor navigation directions into a SURVEY (map/bird's-eye, allocentric) perspective. "
   "Describe the route using the overall spatial LAYOUT and fixed-frame relations between places "
   "(e.g. 'the kitchen lies beyond the hallway', 'the bedroom is on the far side'), INSTEAD of "
   "first-person turn-by-turn commands like 'turn left'. CRITICAL: keep the EXACT same path, the same "
   "start and destination, and the same ordered sequence of rooms/landmarks; never add or drop a waypoint "
   "or change which way the path actually goes. Output ONLY the rewritten instruction.",
 'landmark':
   "You rewrite indoor navigation directions to be strongly LANDMARK-ANCHORED. Tie each movement to a "
   "visible object or landmark (e.g. 'at the painting, ...', 'just past the sofa, ...') and de-emphasize "
   "bare directional words. CRITICAL: keep the EXACT same path, start, destination, ordered waypoints, and "
   "all turns correct. Output ONLY the rewritten instruction.",
 'route_canon':
   "You rewrite navigation directions into plain, first-person, turn-by-turn R2R style "
   "(e.g. 'Walk forward', 'Turn left', 'Go up the stairs', 'Stop at the door'). Make it concise and "
   "egocentric. CRITICAL: keep the EXACT same path, start, destination, and ordered waypoints. "
   "Output ONLY the rewritten instruction.",
}[FRAME]

src = json.load(open(IN_TEXT))
ids = list(src)[:MAXN] if MAXN else list(src)
print(f'reframe FRAME={FRAME} | {len(ids)} instructions | model=Qwen2.5-VL', flush=True)

proc = AutoProcessor.from_pretrained(QWENVL)
proc.tokenizer.padding_side = 'left'
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(QWENVL, dtype=torch.bfloat16).to('cuda').eval()


def msgs(t):
    return [{'role': 'system', 'content': [{'type': 'text', 'text': SYS}]},
            {'role': 'user', 'content': [{'type': 'text', 'text': f'Directions: {t}\nRewrite:'}]}]


out = {}
for s in range(0, len(ids), BS):
    chunk = ids[s:s+BS]
    prompts = [proc.apply_chat_template(msgs(src[i]), tokenize=False, add_generation_prompt=True) for i in chunk]
    enc = proc(text=prompts, return_tensors='pt', padding=True).to('cuda')
    L = enc['input_ids'].shape[1]
    with torch.no_grad():
        gen = model.generate(**enc, max_new_tokens=200, do_sample=True, temperature=TEMP, top_p=0.9)
    for j, i in enumerate(chunk):
        out[i] = proc.batch_decode(gen[j:j+1, L:], skip_special_tokens=True)[0].strip().replace('\n', ' ')
    if s % (BS*10) == 0:
        print(f'  {s+len(chunk)}/{len(ids)}', flush=True)

json.dump(out, open(OUT, 'w'), indent=2)
print(f'wrote {len(out)} -> {OUT}')
print('sample:', list(out.items())[0])
