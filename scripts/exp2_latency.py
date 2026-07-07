#!/usr/bin/env python3
"""Exp-2 operational column: per-instruction latency (batch-1 = deployment-realistic),
param count, and peak VRAM for a rewriter, measured on the same GPU. Run once per model
(in that model's env); join via exp2_assemble_table.py.

  # SCFE deployed rewriter (gsavln):
  MODEL=experiments/exp3/rewriter_moira_all_s627 BACKEND=t5 python scripts/exp2_latency.py
  # untrained flan-t5-base control (gsavln):
  MODEL=google/flan-t5-base BACKEND=t5 python scripts/exp2_latency.py
  # Qwen2.5-VL-7B on-robot LLM (ace0_5090):
  BACKEND=qwenvl STYLEB_QWENVL=<snap> CUDA_VISIBLE_DEVICES=0 \
    /home/kj/anaconda3/envs/ace0_5090/bin/python scripts/exp2_latency.py
"""
import os, json, time, statistics as st
C2 = '/home/kj/GSA_family/contribution2'
BACKEND = os.environ.get('BACKEND', 't5')
N = int(os.environ.get('N', '100'))
OUTDIR = f'{C2}/experiments/exp2'; os.makedirs(OUTDIR, exist_ok=True)
PROMPT = 'normalize navigation instruction to plain style: '
import torch

# timing workload = N real moira instructions
ANNO = f'{C2}/gr_duet_src/datasets/R2R/annotations/ESA_Dataset/Validation/Residential/User'
d = json.load(open(f'{ANNO}/moira.json'))
texts = [ins for it in d for ins in it['instructions']][:N]

def bench(fn, name, model):
    for _ in range(3): fn(texts[0])              # warmup
    torch.cuda.synchronize()
    ts = []
    for t in texts:
        torch.cuda.synchronize(); a = time.perf_counter()
        fn(t)
        torch.cuda.synchronize(); ts.append((time.perf_counter() - a) * 1000)
    params = sum(p.numel() for p in model.parameters()) / 1e6
    vram = torch.cuda.max_memory_allocated() / 1e9
    rec = {'model': name, 'backend': BACKEND, 'n': len(ts), 'params_M': round(params, 1),
           'latency_ms_mean': round(st.mean(ts), 1), 'latency_ms_median': round(st.median(ts), 1),
           'latency_ms_p95': round(sorted(ts)[int(0.95 * len(ts))], 1),
           'peak_vram_GB': round(vram, 2), 'gpu': torch.cuda.get_device_name(0)}
    out = f'{OUTDIR}/latency_{name}.json'
    json.dump(rec, open(out, 'w'), indent=2)
    print(json.dumps(rec, indent=2)); print('wrote', out)

torch.cuda.reset_peak_memory_stats()
if BACKEND == 't5':
    os.environ.pop('HF_HUB_OFFLINE', None); os.environ.pop('TRANSFORMERS_OFFLINE', None)
    from transformers import AutoTokenizer, T5ForConditionalGeneration
    MODEL = os.environ.get('MODEL', 'google/flan-t5-base')
    name = MODEL.rstrip('/').split('/')[-1]
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = T5ForConditionalGeneration.from_pretrained(MODEL).cuda().eval()
    def fn(t):
        with torch.no_grad():
            inp = tok([PROMPT + t], return_tensors='pt', truncation=True, max_length=200).to('cuda')
            model.generate(**inp, max_length=200, num_beams=4)
    bench(fn, name, model)
elif BACKEND == 'qwenvl':
    os.environ.setdefault('HF_HUB_OFFLINE', '1'); os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    PATH = os.environ['STYLEB_QWENVL']; name = 'qwen2.5-vl-7b'
    proc = AutoProcessor.from_pretrained(PATH)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(PATH, dtype=torch.bfloat16).to('cuda').eval()
    SYS = 'Normalize this navigation instruction to plain style. Output only the plain instruction.'
    def fn(t):
        with torch.no_grad():
            m = [{'role': 'system', 'content': [{'type': 'text', 'text': SYS}]},
                 {'role': 'user', 'content': [{'type': 'text', 'text': t}]}]
            p = proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
            enc = proc(text=[p], return_tensors='pt').to('cuda')
            model.generate(**enc, max_new_tokens=160, do_sample=False)
    bench(fn, name, model)
else:
    raise SystemExit('BACKEND must be t5 | qwenvl')
