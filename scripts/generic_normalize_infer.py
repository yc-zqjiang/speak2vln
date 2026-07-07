#!/usr/bin/env python3
"""Gate-0 / Exp-3 input-only FLOOR controls: apply an UNTRAINED model to a user's
held-out test instructions ([600:1200] of the sorted clean Gate-0 eval ids) and
write a rewrite json for navigator eval via run_gate1.sh. No per-user training.

This isolates how much of SCFE's gain is (a) re-tokenization / paraphrase noise
(ARM=paraphrase) vs (b) the prompt + base model alone, with NO per-user training
(ARM=generic_zs) -- the two controls that, if they match SCFE, kill the per-user
claim as a wrapper effect.

  REGION=Residential USER=moira ARM=paraphrase  python scripts/generic_normalize_infer.py
  REGION=Residential USER=moira ARM=generic_zs  python scripts/generic_normalize_infer.py

ARM -> prompt prefix:
  paraphrase : "paraphrase, keep the same style: "         (style-preserving floor)
  generic_zs : "normalize navigation instruction to plain style: "  (SCFE prompt, UNTRAINED model)
Optional: MODEL (default google/flan-t5-base, UNTRAINED), BACKTRANS=1 (EN->DE->EN, ignores ARM prompt).
"""
import os, json
os.environ.pop('HF_HUB_OFFLINE', None); os.environ.pop('TRANSFORMERS_OFFLINE', None)
import torch
from transformers import AutoTokenizer, T5ForConditionalGeneration

C2 = '/home/kj/GSA_family/contribution3'
REGION = os.environ.get('REGION', 'Residential')
USER   = os.environ.get('USER_', os.environ.get('USER', 'moira'))
ARM    = os.environ.get('ARM', 'generic_zs')
MODEL  = os.environ.get('MODEL', 'google/flan-t5-base')   # UNTRAINED base on purpose
N0, N1 = 600, 1200
PROMPTS = {
    'paraphrase': 'paraphrase, keep the same style: ',
    'generic_zs': 'normalize navigation instruction to plain style: ',
}
PREFIX = PROMPTS.get(ARM, PROMPTS['generic_zs'])
ANNO   = f'{C2}/gr_duet_src/datasets/R2R/annotations/ESA_Dataset/Validation/{REGION}/User'
PE     = f'{C2}/experiments/gate0_official_clean/per_ep/Validation_{REGION}_User_{USER}.json'
OUTDIR = f'{C2}/experiments/baselines'; os.makedirs(OUTDIR, exist_ok=True)
OUT    = f'{OUTDIR}/{REGION}_{USER}_{ARM}.json'

# resolve the held-out test ids (path-disjoint from training paths 1-600)
import glob
d = json.load(open(f'{ANNO}/{USER}.json'))
id2t = {f"{it['path_id']}_{j}": ins for it in d for j, ins in enumerate(it['instructions'])}
# Align EXACTLY to the SCFE official baseline ids (so the paired McNemar vs the SCFE
# no-rewrite row is on identical episodes). IDPOOL defaults to that per_ep dir.
IDPOOL = os.environ.get('IDPOOL', f'{C2}/experiments/exp3_official/per_ep_canon_{USER}_all_raw')
if IDPOOL and os.path.exists(IDPOOL):
    pf = sorted(glob.glob(os.path.join(IDPOOL, 'Validation_*.json')))[0] if os.path.isdir(IDPOOL) else IDPOOL
    pool = json.load(open(pf)); pool = pool.get('success', pool) if isinstance(pool, dict) else pool
    ids = [i for i in sorted(pool) if i in id2t]
    print(f'{REGION}/{USER} ARM={ARM} MODEL={MODEL}: {len(ids)} ids aligned to {os.path.basename(IDPOOL)}')
else:
    ev = json.load(open(PE))['success']
    ids = [i for i in sorted(ev.keys())[N0:N1] if i in id2t]
    print(f'{REGION}/{USER} ARM={ARM} MODEL={MODEL}: {len(ids)} held-out test ids (gate0_clean[600:1200])')

gen = {}
B = 64
if os.environ.get('BACKTRANS') == '1':
    # off-the-shelf, task-agnostic normalization via round-trip translation
    from transformers import MarianMTModel, MarianTokenizer
    def load(mn):
        return MarianTokenizer.from_pretrained(mn), MarianMTModel.from_pretrained(mn).cuda().eval()
    ef_t, ef_m = load('Helsinki-NLP/opus-mt-en-de')
    fe_t, fe_m = load('Helsinki-NLP/opus-mt-de-en')
    def mt(texts, t, m):
        out = []
        with torch.no_grad():
            for s in range(0, len(texts), B):
                ch = texts[s:s+B]
                enc = t(ch, return_tensors='pt', padding=True, truncation=True, max_length=200).to('cuda')
                o = m.generate(**enc, max_length=220, num_beams=4)
                out += t.batch_decode(o, skip_special_tokens=True)
        return out
    src = [id2t[i] for i in ids]
    de = mt(src, ef_t, ef_m); en = mt(de, fe_t, fe_m)
    gen = {i: t for i, t in zip(ids, en)}
else:
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = T5ForConditionalGeneration.from_pretrained(MODEL).cuda().eval()
    with torch.no_grad():
        for s in range(0, len(ids), B):
            chunk = ids[s:s+B]
            inp = tok([PREFIX + id2t[i] for i in chunk], return_tensors='pt',
                      padding=True, truncation=True, max_length=200).to('cuda')
            out = model.generate(**inp, max_length=200, num_beams=4)
            for i, o in zip(chunk, out):
                txt = tok.decode(o, skip_special_tokens=True)
                # untrained flan-t5 often echoes the instruction prefix; strip it so the
                # navigator gets the model's actual (echoed) attempt, not prompt junk
                if txt.lower().startswith(PREFIX.strip().lower()):
                    txt = txt[len(PREFIX.strip()):].lstrip(' :')
                gen[i] = txt.strip()

json.dump(gen, open(OUT, 'w'), indent=0)
print('wrote', OUT, f'({len(gen)})')
for i in ids[:3]:
    print(' RAW:', id2t[i][:100]); print(' GEN:', gen[i][:100]); print()
