#!/usr/bin/env python3
"""Exp-3 inference: apply the trained LOUO rewriter to the held-out user's FRESH
paths (601-1200, path-disjoint from training paths 1-600), producing canonical
instructions. Writes a rewrite json for navigator eval.
Usage: HELDOUT=moira python scripts/exp3_infer.py
"""
import os, json
os.environ.pop('HF_HUB_OFFLINE', None); os.environ.pop('TRANSFORMERS_OFFLINE', None)
import torch
from transformers import AutoTokenizer, T5ForConditionalGeneration

C2 = '/home/kj/GSA_family/contribution3'
HELDOUT = os.environ.get('HELDOUT', 'moira')
MODE = os.environ.get('MODE', 'louo')
SEED = int(os.environ.get('SEED', '627'))
SUF = f'{MODE}_s{SEED}'
N0, N1 = 600, 1200   # fresh held-out paths (disjoint from training 0:600)
MODEL = f'{C2}/experiments/exp3/rewriter_{HELDOUT}_{SUF}'
PREFIX = 'normalize navigation instruction to plain style: '
ANNO = f'{C2}/gr_duet_src/datasets/R2R/annotations/ESA_Dataset/Validation/Residential/User'
OUTDIR = f'{C2}/experiments/exp3'; os.makedirs(OUTDIR, exist_ok=True)

# raw instructions for the held-out user on the FRESH eval ids
d = json.load(open(f'{ANNO}/{HELDOUT}.json'))
id2t = {f"{it['path_id']}_{j}": ins for it in d for j, ins in enumerate(it['instructions'])}
ev = json.load(open(f'{C2}/experiments/gate0/per_ep/Validation_Residential_User_{HELDOUT}.json'))['success']
ids = sorted(ev.keys())[N0:N1]
print(f'{HELDOUT}: {len(ids)} fresh eval ids (paths {N0}:{N1})')

tok = AutoTokenizer.from_pretrained(MODEL)
model = T5ForConditionalGeneration.from_pretrained(MODEL).cuda().eval()
gen = {}
B = 64
with torch.no_grad():
    for s in range(0, len(ids), B):
        chunk = ids[s:s+B]
        inp = tok([PREFIX + id2t[i] for i in chunk], return_tensors='pt',
                  padding=True, truncation=True, max_length=160).to('cuda')
        out = model.generate(**inp, max_length=160, num_beams=4)
        for i, o in zip(chunk, out):
            gen[i] = tok.decode(o, skip_special_tokens=True)
json.dump(gen, open(f'{OUTDIR}/{HELDOUT}_{SUF}_test_trained_rewrite.json', 'w'), indent=0)
json.dump({i: id2t[i] for i in ids}, open(f'{OUTDIR}/{HELDOUT}_{SUF}_test_raw.json', 'w'), indent=0)
print('wrote', f'{OUTDIR}/{HELDOUT}_{SUF}_test_trained_rewrite.json', '(', len(gen), ')')
print('--- 3 samples (raw -> trained-rewrite) ---')
for i in ids[:3]:
    print(' RAW :', id2t[i][:110]); print(' GEN :', gen[i][:110])
