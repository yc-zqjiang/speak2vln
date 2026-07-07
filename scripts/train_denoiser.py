#!/usr/bin/env python3
"""CERTIN 2nd-instance: train a flan-T5-base DENOISER (noised -> clean) for a NON-STYLE input
shift, so the same selective-certification machinery wraps a different shift. Fork of exp3_train.py.
Training corpus = clean canonical R2R-style instructions (pooled GSA-R2R canon_600), corrupted on
the fly by scripts.gen_noise_shift.corrupt(). Applied ZERO-SHOT to noised IR2R (cross-benchmark,
the same transfer pattern SCFE already uses).

Usage: [CLEAN_GLOB=...] [NOISE_RATE=0.5] [OUT=...] python scripts/train_denoiser.py
"""
import os, json, glob, random
os.environ.pop('HF_HUB_OFFLINE', None); os.environ.pop('TRANSFORMERS_OFFLINE', None)
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, T5ForConditionalGeneration
from scripts.gen_noise_shift import corrupt

CLEAN_GLOB = os.environ.get('CLEAN_GLOB', '/home/kj/GSA_family/contribution3/experiments/gate1/Residential_*_canon_600.json')
NOISE_RATE = float(os.environ.get('NOISE_RATE', '0.5'))
SEED = int(os.environ.get('SEED', '627'))
OUT = os.environ.get('OUT', '/home/kj/GSA_family/contribution3/experiments/certin_shift/denoiser')
MODEL = 'google/flan-t5-base'
PREFIX = 'denoise navigation instruction: '
EPOCHS, BS, LR = 10, 16, 3e-4
torch.manual_seed(SEED); random.seed(SEED)

clean = {}
for f in glob.glob(CLEAN_GLOB):
    d = json.load(open(f))
    for k, v in d.items():
        if isinstance(v, str):
            clean[f'{os.path.basename(f)}::{k}'] = v
pairs = [(corrupt(v, NOISE_RATE), v) for v in clean.values()]
pairs = [(a, b) for a, b in pairs if a.strip() and b.strip()]
print(f'denoiser: {len(pairs)} (noised->clean) pairs from {CLEAN_GLOB} | rate={NOISE_RATE}', flush=True)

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
total = EPOCHS * len(dl)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=total, pct_start=0.05)
for ep in range(EPOCHS):
    tot = 0.0
    for batch in dl:
        batch = {k: v.cuda() for k, v in batch.items()}
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss = model(**batch).loss
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); tot += loss.item()
    print(f'epoch {ep+1}/{EPOCHS}  loss {tot/len(dl):.4f}', flush=True)
os.makedirs(OUT, exist_ok=True)
model.save_pretrained(OUT); tok.save_pretrained(OUT)
print('saved denoiser ->', OUT, flush=True)
