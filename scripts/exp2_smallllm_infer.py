#!/usr/bin/env python3
"""Exp-2 SR-regime baseline: an on-robot, UNTRAINED small LLM as a styled->canonical
rewriter (zero-shot and few-shot), applied to a user's held-out test instructions
([600:1200] of the clean Gate-0 eval ids). Writes a rewrite json consumable by
run_gate1.sh -- a REAL table row to compare head-to-head against per-user-trained SCFE.

WHY: the param/latency-MATCHED baseline is flan-t5-base UNTRAINED (same architecture &
size as SCFE, only NOT per-user trained). If trained SCFE beats it, per-user training is
the contribution, not the prompt/model. A larger instruct LLM (local Qwen2.5-VL-7B) is the
STRONG baseline: if even a 7B few-shot trails SCFE, the gain is not generic prompting.

  # T5 baseline (gsavln env), few-shot with KSHOT of the user's own styled->canonical pairs:
  REGION=Residential USER_=moira MODE=fewshot BACKEND=t5 python scripts/exp2_smallllm_infer.py
  # Qwen2.5-VL strong baseline (ace0_5090 env):
  REGION=Residential USER_=moira MODE=fewshot BACKEND=qwenvl STYLEB_QWENVL=<snap> \
    CUDA_VISIBLE_DEVICES=0 /home/kj/anaconda3/envs/ace0_5090/bin/python scripts/exp2_smallllm_infer.py

MODE=zeroshot|fewshot ; KSHOT (default 6) ; MODEL (t5 default google/flan-t5-base, UNTRAINED).
"""
import os, json, random
C2 = '/home/kj/GSA_family/contribution2'
REGION  = os.environ.get('REGION', 'Residential')
USER    = os.environ.get('USER_', os.environ.get('USER', 'moira'))
MODE    = os.environ.get('MODE', 'fewshot')
KSHOT   = int(os.environ.get('KSHOT', '6'))
BACKEND = os.environ.get('BACKEND', 't5')
N0, N1  = 600, 1200
ANNO    = f'{C2}/gr_duet_src/datasets/R2R/annotations/ESA_Dataset/Validation/{REGION}/User'
PE      = f'{C2}/experiments/gate0_official_clean/per_ep/Validation_{REGION}_User_{USER}.json'
GATE1   = f'{C2}/experiments/gate1'
OUTDIR  = f'{C2}/experiments/exp2'; os.makedirs(OUTDIR, exist_ok=True)
CANON_PROMPT = 'normalize navigation instruction to plain style: '
random.seed(627)

# held-out test ids (path-disjoint from training 1-600), aligned EXACTLY to the SCFE
# official baseline ids so the head-to-head McNemar vs SCFE is on identical episodes
import glob
d = json.load(open(f'{ANNO}/{USER}.json'))
id2t = {f"{it['path_id']}_{j}": ins for it in d for j, ins in enumerate(it['instructions'])}
IDPOOL = os.environ.get('IDPOOL', f'{C2}/experiments/exp3_official/per_ep_canon_{USER}_all_raw')
if IDPOOL and os.path.exists(IDPOOL):
    pf = sorted(glob.glob(os.path.join(IDPOOL, 'Validation_*.json')))[0] if os.path.isdir(IDPOOL) else IDPOOL
    pool = json.load(open(pf)); pool = pool.get('success', pool) if isinstance(pool, dict) else pool
    ids = [i for i in sorted(pool) if i in id2t]
else:
    ev = json.load(open(PE))['success']
    ids = [i for i in sorted(ev.keys())[N0:N1] if i in id2t]
MAXN = int(os.environ.get('MAX', '0'))
if MAXN:
    ids = ids[:MAXN]

# few-shot exemplars: the user's OWN styled->canonical pairs from training paths 1-600
exemplars = []
if MODE == 'fewshot':
    raw = json.load(open(f'{GATE1}/{REGION}_{USER}_raw_600.json'))
    can = json.load(open(f'{GATE1}/{REGION}_{USER}_canon_600.json'))
    shared = [k for k in raw if k in can]
    exemplars = [(raw[k], can[k]) for k in random.sample(shared, min(KSHOT, len(shared)))]

tag = os.environ.get('MODEL', 'google/flan-t5-base').split('/')[-1] if BACKEND == 't5' else 'qwen2.5-vl-7b'
OUT = f'{OUTDIR}/smallllm_{tag}_{REGION}_{USER}_{MODE}.json'
print(f'{REGION}/{USER} BACKEND={BACKEND} MODE={MODE} KSHOT={len(exemplars)}: {len(ids)} held-out ids -> {OUT}')

gen = {}
if BACKEND == 't5':
    os.environ.pop('HF_HUB_OFFLINE', None); os.environ.pop('TRANSFORMERS_OFFLINE', None)
    import torch
    from transformers import AutoTokenizer, T5ForConditionalGeneration
    MODEL = os.environ.get('MODEL', 'google/flan-t5-base')
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = T5ForConditionalGeneration.from_pretrained(MODEL).cuda().eval()
    def make_input(styled):
        if exemplars:
            shots = ''.join(f'styled: {s}\nplain: {c}\n' for s, c in exemplars)
            return f'{shots}{CANON_PROMPT}{styled}'
        return f'{CANON_PROMPT}{styled}'
    B = 32
    with torch.no_grad():
        for s in range(0, len(ids), B):
            chunk = ids[s:s+B]
            inp = tok([make_input(id2t[i]) for i in chunk], return_tensors='pt',
                      padding=True, truncation=True, max_length=512).to('cuda')
            out = model.generate(**inp, max_length=200, num_beams=4)
            for i, o in zip(chunk, out):
                gen[i] = tok.decode(o, skip_special_tokens=True)
elif BACKEND == 'qwenvl':
    os.environ.setdefault('HF_HUB_OFFLINE', '1'); os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    PATH = os.environ['STYLEB_QWENVL']
    proc = AutoProcessor.from_pretrained(PATH); proc.tokenizer.padding_side = 'left'
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(PATH, dtype=torch.bfloat16).to('cuda').eval()
    SYS = ("You normalize a navigation instruction written in a user's idiosyncratic style back into "
           "plain, canonical R2R phrasing. Preserve every direction, ordinal, count, and landmark exactly. "
           "Output ONLY the plain instruction.")
    def msgs(styled):
        w = lambda t: [{'type': 'text', 'text': t}]
        m = [{'role': 'system', 'content': w(SYS)}]
        for s, c in exemplars:
            m += [{'role': 'user', 'content': w(s)}, {'role': 'assistant', 'content': w(c)}]
        m += [{'role': 'user', 'content': w(styled)}]
        return m
    B = 8
    with torch.no_grad():
        for s in range(0, len(ids), B):
            chunk = ids[s:s+B]
            prompts = [proc.apply_chat_template(msgs(id2t[i]), tokenize=False, add_generation_prompt=True)
                       for i in chunk]
            enc = proc(text=prompts, return_tensors='pt', padding=True).to('cuda')
            L = enc['input_ids'].shape[1]
            out = model.generate(**enc, max_new_tokens=160, do_sample=False, num_beams=1)
            for k, i in enumerate(chunk):
                gen[i] = proc.batch_decode(out[k:k+1, L:], skip_special_tokens=True)[0].strip()
else:
    raise SystemExit('BACKEND must be t5 | qwenvl')

json.dump(gen, open(OUT, 'w'), indent=0)
print('wrote', OUT, f'({len(gen)})')
for i in ids[:3]:
    print(' STYLED:', id2t[i][:100]); print(' PLAIN :', gen[i][:100]); print()
