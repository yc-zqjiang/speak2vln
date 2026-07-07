#!/usr/bin/env python3
"""Region-parametrized SCFE rewriter inference for the OFFICIAL-baseline experiments.
Applies a trained rewriter to a user's held-out test instructions ([600:1200] of the
sorted clean Gate-0 eval ids for that region) and writes raw + trained-rewrite jsons.
Reuses the rewriter (navigator-agnostic). For Non-residential this also tests the
rewriter's CROSS-REGION generalization (trained on Residential styled->canonical).
  REGION=Non-residential HELDOUT=moira SEED=627 python scripts/exp3_infer_region.py
"""
import os, json
os.environ.pop('HF_HUB_OFFLINE', None); os.environ.pop('TRANSFORMERS_OFFLINE', None)
import torch
from transformers import AutoTokenizer, T5ForConditionalGeneration

C2 = '/home/kj/GSA_family/contribution3'
REGION  = os.environ.get('REGION', 'Non-residential')
HELDOUT = os.environ.get('HELDOUT', 'moira')
SEED    = int(os.environ.get('SEED', '627'))
MODE    = 'all'
SUF     = f'{MODE}_s{SEED}'
N0, N1  = 600, 1200
MODEL   = f'{C2}/experiments/exp3/rewriter_{HELDOUT}_{SUF}'
PREFIX  = 'normalize navigation instruction to plain style: '
ANNO    = f'{C2}/gr_duet_src/datasets/R2R/annotations/ESA_Dataset/Validation/{REGION}/User'
# clean (single-GPU, untruncated) Gate-0 per-episode flags define the eval id pool
PE      = f'{C2}/experiments/gate0_official_clean/per_ep/Validation_{REGION}_User_{HELDOUT}.json'
OUTDIR  = f'{C2}/experiments/exp3_official'; os.makedirs(OUTDIR, exist_ok=True)
TAG     = f'{HELDOUT}_{REGION}_{SUF}'

d = json.load(open(f'{ANNO}/{HELDOUT}.json'))
id2t = {f"{it['path_id']}_{j}": ins for it in d for j, ins in enumerate(it['instructions'])}
ev = json.load(open(PE))['success']
ids = [i for i in sorted(ev.keys())[N0:N1] if i in id2t]
print(f'{REGION}/{HELDOUT}: {len(ids)} held-out test ids ([{N0}:{N1}] of {len(ev)} clean eval ids)')

tok = AutoTokenizer.from_pretrained(MODEL)
model = T5ForConditionalGeneration.from_pretrained(MODEL).cuda().eval()
gen = {}; B = 64
with torch.no_grad():
    for s in range(0, len(ids), B):
        chunk = ids[s:s+B]
        inp = tok([PREFIX + id2t[i] for i in chunk], return_tensors='pt',
                  padding=True, truncation=True, max_length=200).to('cuda')
        out = model.generate(**inp, max_length=200, num_beams=4)
        for i, o in zip(chunk, out):
            gen[i] = tok.decode(o, skip_special_tokens=True)
json.dump(gen, open(f'{OUTDIR}/{TAG}_test_trained_rewrite.json', 'w'), indent=0)
json.dump({i: id2t[i] for i in ids}, open(f'{OUTDIR}/{TAG}_test_raw.json', 'w'), indent=0)
print('wrote', f'{OUTDIR}/{TAG}_test_{{raw,trained_rewrite}}.json', f'({len(gen)})')
for i in ids[:2]:
    print(' RAW :', id2t[i][:100]); print(' GEN :', gen[i][:100])
