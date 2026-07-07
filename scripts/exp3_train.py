#!/usr/bin/env python3
"""Exp-3: train a flan-T5-base styled->canonical rewriter, LEAVE-ONE-USER-OUT.
Manual PyTorch loop (no HF Trainer/accelerate dependency). Train on the 4 users
!= HELDOUT (styled->canonical pairs on Residential paths 1-600).
Usage: HELDOUT=moira python scripts/exp3_train.py"""
import os, json, random
os.environ.pop('HF_HUB_OFFLINE', None); os.environ.pop('TRANSFORMERS_OFFLINE', None)
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, T5ForConditionalGeneration

G = '/home/kj/GSA_family/contribution2/experiments/gate1'
HELDOUT = os.environ.get('HELDOUT', 'moira')
MODE = os.environ.get('MODE', 'louo')   # louo=4 others | self=target only | all=5 users
SEED = int(os.environ.get('SEED', '627'))
SUF = f'{MODE}_s{SEED}'
ALL = ['child', 'keith', 'moira', 'rachel', 'sheldon']
USERS = {'louo': [u for u in ALL if u != HELDOUT], 'self': [HELDOUT], 'all': ALL}[MODE]
OUT = f'/home/kj/GSA_family/contribution2/experiments/exp3/rewriter_{HELDOUT}_{SUF}'
MODEL = 'google/flan-t5-base'
PREFIX = 'normalize navigation instruction to plain style: '
EPOCHS, BS, LR = 10, 16, 3e-4
torch.manual_seed(SEED); random.seed(SEED)

pairs = []
for u in USERS:
    raw = json.load(open(f'{G}/Residential_{u}_raw_600.json'))
    can = json.load(open(f'{G}/Residential_{u}_canon_600.json'))
    pairs += [(raw[i], can[i]) for i in raw if i in can]
print(f'HELDOUT={HELDOUT} MODE={MODE} SEED={SEED} | train users={USERS} | {len(pairs)} pairs', flush=True)

tok = AutoTokenizer.from_pretrained(MODEL)
model = T5ForConditionalGeneration.from_pretrained(MODEL).cuda().train()

def collate(batch):
    src = [PREFIX + s for s, _ in batch]; tgt = [t for _, t in batch]
    x = tok(src, return_tensors='pt', padding=True, truncation=True, max_length=160)
    y = tok(text_target=tgt, return_tensors='pt', padding=True, truncation=True, max_length=160)
    labels = y['input_ids'].clone(); labels[labels == tok.pad_token_id] = -100
    x['labels'] = labels
    return x

dl = DataLoader(pairs, batch_size=BS, shuffle=True, collate_fn=collate)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
total = EPOCHS * len(dl); step = 0
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=total, pct_start=0.05)
for ep in range(EPOCHS):
    tot = 0.0
    for batch in dl:
        batch = {k: v.cuda() for k, v in batch.items()}
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss = model(**batch).loss
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); step += 1; tot += loss.item()
    print(f'epoch {ep+1}/{EPOCHS}  loss {tot/len(dl):.4f}', flush=True)
os.makedirs(OUT, exist_ok=True)
model.save_pretrained(OUT); tok.save_pretrained(OUT)
print('saved rewriter ->', OUT, flush=True)
