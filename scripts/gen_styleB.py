#!/usr/bin/env python3
"""Exp-1 (break circularity): re-style plain navigation instructions into the
moira persona using a DIFFERENT generator family than the one (Claude) that
supervised the SCFE rewriter. The persona is anchored ONLY by benchmark-provided
exemplars (GSA-R2R User-split raw_600), NOT by Claude canon -> no lexical leakage.

If the FROZEN moira rewriter still recovers SR on this GenB styling, it is not
merely inverting its own training transform.

Backends (pick one via env):
  (A) OpenAI-compatible chat endpoint  -- set STYLEB_API_BASE + STYLEB_API_KEY + STYLEB_MODEL
      e.g. STYLEB_API_BASE=https://api.openai.com/v1 STYLEB_MODEL=gpt-4o
  (B) local HF causal LM               -- set STYLEB_HF_MODEL  (e.g. Qwen/Qwen2.5-7B-Instruct)

Input (one of):
  IN_TEXT  a {instr_id: plain_text} json
  IN_TOUR  an IR2R tour file (default experiments/ir2r_user/ir2r_val_unseen.json) ->
           extracts {instr_id: instruction} from every tour episode
Output:
  OUT      default experiments/ir2r_user/moira_styledB_full.json   {instr_id: styledB}
Other env: PERSONA (default moira), KSHOT (default 8), MAX (cap for smoke test, 0=all).

  STYLEB_HF_MODEL=Qwen/Qwen2.5-7B-Instruct PERSONA=moira python scripts/gen_styleB.py
"""
import os, json, sys, time, random

C2 = '/home/kj/GSA_family/contribution2'
BASE = f'{C2}/experiments/ir2r_user'
PERSONA = os.environ.get('PERSONA', 'moira')
KSHOT = int(os.environ.get('KSHOT', '8'))
MAXN = int(os.environ.get('MAX', '0'))
OUT = os.environ.get('OUT', f'{BASE}/{PERSONA}_styledB_full.json')
random.seed(627)

# ---- inputs to be styled: plain {id: text} ----
if os.environ.get('IN_TEXT'):
    plain = json.load(open(os.environ['IN_TEXT']))
else:
    tour_f = os.environ.get('IN_TOUR', f'{BASE}/ir2r_val_unseen.json')
    d = json.load(open(tour_f)); plain = {}
    for t in d['tours']:
        for ep in t['episodes']:
            plain[ep['instr_id']] = ep['instruction']
ids = sorted(plain)
if MAXN: ids = ids[:MAXN]
print(f'to re-style: {len(ids)} instructions into persona={PERSONA} (KSHOT={KSHOT})')

# ---- persona exemplars: plain(canon) -> styled(raw), benchmark-provided, no Claude leak ----
GATE1 = f'{C2}/experiments/gate1'
canon = json.load(open(f'{GATE1}/Residential_{PERSONA}_canon_600.json'))
raw   = json.load(open(f'{GATE1}/Residential_{PERSONA}_raw_600.json'))
shared = [k for k in raw if k in canon]
EXEMPLAR_MODE = os.environ.get('EXEMPLAR_MODE', 'random')   # 'florid' = most-transformed pairs
if EXEMPLAR_MODE == 'florid':
    import difflib
    shared = sorted(shared, key=lambda k: difflib.SequenceMatcher(None, canon[k], raw[k]).ratio())
    chosen = shared[:min(KSHOT, len(shared))]               # lowest canon<->raw similarity = most ornate
else:
    chosen = random.sample(shared, min(KSHOT, len(shared)))
exemplars = [(canon[k], raw[k]) for k in chosen]

STRONG = os.environ.get('STRONG') == '1'                    # crank ornateness for bigger headroom
TEMP   = float(os.environ.get('TEMP', '0.7'))
if STRONG:
    SYS = (f"You restyle robot navigation instructions into the MAXIMALLY ornate, verbose, archaic "
           f"idiom of user '{PERSONA}' -- florid Victorian-aristocratic prose, lavish vocabulary, "
           f"elaborate clauses. Replace every plain word with its most elaborate synonym "
           f"(walk->perambulate, room->chamber, door->portal, stairs->grand staircase, stop->come to "
           f"a graceful halt). CRITICAL: preserve EVERY direction (left/right/straight/around), every "
           f"ordinal (first/second/...), every count, and every landmark EXACTLY -- never alter the "
           f"route. Output ONLY the restyled instruction, no preamble.")
else:
    SYS = (f"You restyle robot navigation instructions into the writing style of a specific "
           f"user named '{PERSONA}'. Rewrite the user's PLAIN instruction into {PERSONA}'s "
           f"ornate, verbose personal idiom. CRITICAL: preserve EVERY navigation detail exactly "
           f"-- all directions (left/right/straight/around), all ordinals (first/second/...), all "
           f"counts, and all landmarks. Change only surface word choice and phrasing, never the route. "
           f"Output ONLY the restyled instruction, no preamble.")

def build_messages(plain_text, structured=False):
    # VL processors require content as a list of {"type":"text",...}; chat LMs take a plain string.
    wrap = (lambda t: [{'type': 'text', 'text': t}]) if structured else (lambda t: t)
    msgs = [{'role': 'system', 'content': wrap(SYS)}]
    for p, s in exemplars:
        msgs.append({'role': 'user', 'content': wrap(p)})
        msgs.append({'role': 'assistant', 'content': wrap(s)})
    msgs.append({'role': 'user', 'content': wrap(plain_text)})
    return msgs

# ---- backend ----
API_BASE = os.environ.get('STYLEB_API_BASE') or os.environ.get('OPENAI_BASE_URL')
QWENVL   = os.environ.get('STYLEB_QWENVL')      # local Qwen2.5-VL snapshot dir (run in ace0_5090 env)
HF_MODEL = os.environ.get('STYLEB_HF_MODEL')    # local plain chat causal-LM

if API_BASE:
    import requests
    KEY = os.environ.get('STYLEB_API_KEY') or os.environ.get('OPENAI_API_KEY', '')
    MODEL = os.environ.get('STYLEB_MODEL', 'gpt-4o')
    print(f'backend: OpenAI-compatible {API_BASE}  model={MODEL}')
    def style_one(text):
        for attempt in range(5):
            try:
                r = requests.post(f'{API_BASE.rstrip("/")}/chat/completions',
                    headers={'Authorization': f'Bearer {KEY}', 'Content-Type': 'application/json'},
                    json={'model': MODEL, 'messages': build_messages(text),
                          'temperature': TEMP, 'max_tokens': 256}, timeout=60)
                r.raise_for_status()
                return r.json()['choices'][0]['message']['content'].strip()
            except Exception as e:
                if attempt == 4: raise
                time.sleep(2 * (attempt + 1))
    def style_batch(texts): return [style_one(t) for t in texts]
elif QWENVL:
    # Qwen2.5-VL as a TEXT generator. Requires transformers>=4.49 (use the ace0_5090 env,
    # transformers 5.5.0). No device_map (accelerate absent) -> load then .to('cuda').
    os.environ.setdefault('HF_HUB_OFFLINE', '1'); os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    print(f'backend: local Qwen2.5-VL {QWENVL}')
    proc = AutoProcessor.from_pretrained(QWENVL)
    proc.tokenizer.padding_side = 'left'   # left-pad for correct decoder-only generation
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        QWENVL, dtype=torch.bfloat16).to('cuda').eval()
    def style_batch(texts):
        prompts = [proc.apply_chat_template(build_messages(t, structured=True),
                                            tokenize=False, add_generation_prompt=True) for t in texts]
        enc = proc(text=prompts, return_tensors='pt', padding=True).to('cuda')
        L = enc['input_ids'].shape[1]
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=256, do_sample=True,
                                 temperature=TEMP, top_p=0.9)
        return [proc.batch_decode(out[i:i+1, L:], skip_special_tokens=True)[0].strip()
                for i in range(len(texts))]
elif HF_MODEL:
    os.environ.setdefault('HF_HUB_OFFLINE', '1'); os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    print(f'backend: local HF {HF_MODEL}')
    tok = AutoTokenizer.from_pretrained(HF_MODEL)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(HF_MODEL, torch_dtype=torch.bfloat16,
                                                 device_map='cuda').eval()
    def style_batch(texts):
        prompts = [tok.apply_chat_template(build_messages(t), tokenize=False,
                                           add_generation_prompt=True) for t in texts]
        enc = tok(prompts, return_tensors='pt', padding=True, truncation=True,
                  max_length=2048).to('cuda')
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=256, do_sample=True,
                                  temperature=0.7, top_p=0.9, pad_token_id=tok.pad_token_id)
        res = []
        for i in range(len(texts)):
            gen = out[i][enc['input_ids'].shape[1]:]
            res.append(tok.decode(gen, skip_special_tokens=True).strip())
        return res
else:
    sys.exit('gen_styleB: set ONE backend -- STYLEB_QWENVL=<local Qwen2.5-VL snapshot> (run in ace0_5090) '
             'OR STYLEB_API_BASE(+KEY,+MODEL) OR STYLEB_HF_MODEL. '
             'Use a DIFFERENT family than the Claude rewriter-supervision source.')

# ---- resume + run ----
styledB = json.load(open(OUT)) if os.path.exists(OUT) else {}
todo = [i for i in ids if i not in styledB]
print(f'resuming: {len(styledB)} done, {len(todo)} to go')
B = int(os.environ.get('BATCH', '8'))
for s in range(0, len(todo), B):
    chunk = todo[s:s+B]
    outs = style_batch([plain[i] for i in chunk])
    for i, o in zip(chunk, outs):
        styledB[i] = o
    if s % (B * 8) == 0 or s + B >= len(todo):
        json.dump(styledB, open(OUT, 'w'))
        print(f'  {len(styledB)}/{len(ids)} styled', flush=True)
json.dump(styledB, open(OUT, 'w'))
print('wrote', OUT, f'({len(styledB)})')
print('--- 3 samples (plain -> styledB) ---')
for i in ids[:3]:
    print(' PLAIN  :', plain[i][:120]); print(' STYLEDB:', styledB[i][:120]); print()
