#!/usr/bin/env python3
"""IR2R-User SCFE arm: run the trained rewriter over STYLED IR2R val_unseen
instructions, producing canonical (SCFE) text. This is exactly the deployment-time
SCFE front-end applied cross-benchmark (rewriter trained on GSA-R2R).

Env (all optional; defaults reproduce the original moira-vs-Claude arm):
  STYLED_IN  styled input json {instr_id:text}  (default moira_styled_full.json)
  SCFE_OUT   output json filename               (default moira_scfe_full.json)
  MODEL_DIR  rewriter checkpoint dir            (default rewriter_moira_all_s627)
Both STYLED_IN/SCFE_OUT may be a bare filename (resolved under experiments/ir2r_user)
or an absolute path. Set STYLED_IN=moira_styledB_full.json SCFE_OUT=moira_scfeB_full.json
for the Exp-1 cross-generator arm.
"""
import os, json
os.environ.pop('HF_HUB_OFFLINE', None); os.environ.pop('TRANSFORMERS_OFFLINE', None)
import torch
from transformers import AutoTokenizer, T5ForConditionalGeneration

C2 = '/home/kj/GSA_family/contribution3'
BASE = f'{C2}/experiments/ir2r_user'
MODEL = os.environ.get('MODEL_DIR', f'{C2}/experiments/exp3/rewriter_moira_all_s627')
PREFIX = os.environ.get('PREFIX', 'normalize navigation instruction to plain style: ')
_in  = os.environ.get('STYLED_IN', 'moira_styled_full.json')
_out = os.environ.get('SCFE_OUT', 'moira_scfe_full.json')
STYLED_IN = _in  if os.path.isabs(_in)  else f'{BASE}/{_in}'
SCFE_OUT  = _out if os.path.isabs(_out) else f'{BASE}/{_out}'

styled = json.load(open(STYLED_IN))
ids = sorted(styled)
print(f'rewriter={os.path.basename(MODEL)}  in={os.path.basename(STYLED_IN)}  '
      f'out={os.path.basename(SCFE_OUT)}  | {len(ids)} styled instructions')

tok = AutoTokenizer.from_pretrained(MODEL)
model = T5ForConditionalGeneration.from_pretrained(MODEL).cuda().eval()
gen = {}
B = 64
with torch.no_grad():
    for s in range(0, len(ids), B):
        chunk = ids[s:s+B]
        inp = tok([PREFIX + styled[i] for i in chunk], return_tensors='pt',
                  padding=True, truncation=True, max_length=200).to('cuda')
        out = model.generate(**inp, max_length=200, num_beams=4)
        for i, o in zip(chunk, out):
            gen[i] = tok.decode(o, skip_special_tokens=True)
json.dump(gen, open(SCFE_OUT, 'w'))
print('wrote', SCFE_OUT, '(', len(gen), ')')
print('--- 4 samples (styled -> scfe) ---')
for i in ids[:4]:
    print(' STYLED:', styled[i][:120])
    print(' SCFE  :', gen[i][:120])
    print()
