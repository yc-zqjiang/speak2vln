#!/usr/bin/env python3
"""Materialize an IR2R tour-file variant: replace each episode's instruction with a
new text (styled or SCFE-rewritten) and re-tokenize instr_encoding with bert-base-uncased.
Usage: python build_ir2r_variant.py <text_json {instr_id:text}> <out_split>"""
import os, json, sys
os.environ['HF_HUB_OFFLINE']='1'; os.environ['TRANSFORMERS_OFFLINE']='1'
from transformers import AutoTokenizer
TEXT, OUT_SPLIT = sys.argv[1], sys.argv[2]
STD='/home/kj/GSA_family/contribution2/experiments/ir2r_user/ir2r_val_unseen.json'
OUTDIR='/home/kj/GSA_family/contribution2/experiments/ir2r_user'
MAXLEN=200
txt=json.load(open(TEXT))
tok=AutoTokenizer.from_pretrained('bert-base-uncased')
d=json.load(open(STD))
miss=0; n=0
for t in d['tours']:
    for ep in t['episodes']:
        iid=ep['instr_id']
        if iid in txt:
            ep['instruction']=txt[iid]
            ep['instr_encoding']=tok.encode(txt[iid], add_special_tokens=True)[:MAXLEN]
            n+=1
        else:
            miss+=1
d['split']=OUT_SPLIT
out=os.path.join(OUTDIR, f'ir2r_{OUT_SPLIT}.json')
json.dump(d, open(out,'w'))
print(f'wrote {out}: {n} episodes re-encoded, {miss} missing(kept original)')
