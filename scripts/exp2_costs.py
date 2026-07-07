#!/usr/bin/env python3
"""Exp-2 cost column: estimate $/1k-instructions for the LLM-oracle rewrite at each
Claude tier, vs ~$0 marginal for the local distilled flan-T5. Token counts via the
flan-T5 tokenizer (model-agnostic ESTIMATE; label as estimate in the paper). Also
projects the IR2R one-pass total so the cloud oracle's recurring cost is explicit.

  python scripts/exp2_costs.py
"""
import os, json
C2 = '/home/kj/GSA_family/contribution2'
OUTDIR = f'{C2}/experiments/exp2'; os.makedirs(OUTDIR, exist_ok=True)
# USD per 1M tokens (input, output) -- current Claude tiers
PRICE = {'haiku-4.5': (1.0, 5.0), 'sonnet-4.6': (3.0, 15.0), 'opus-4.8': (5.0, 25.0)}
PROMPT_OVERHEAD = int(os.environ.get('PROMPT_OVERHEAD', '120'))  # system+few-shot tokens amortized/call

os.environ.pop('HF_HUB_OFFLINE', None); os.environ.pop('TRANSFORMERS_OFFLINE', None)
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('google/flan-t5-base')

# workload = styled inputs + canonical outputs (SCFE outputs are a good length proxy for an oracle rewrite)
styled = json.load(open(f'{C2}/experiments/ir2r_user/moira_styled_full.json'))
canon  = json.load(open(f'{C2}/experiments/ir2r_user/moira_scfe_full.json'))
ids = [i for i in styled if i in canon]
ntok = lambda s: len(tok(s).input_ids)
mi = sum(ntok(styled[i]) for i in ids) / len(ids) + PROMPT_OVERHEAD
mo = sum(ntok(canon[i]) for i in ids) / len(ids)

per_1k, ir2r_once = {}, {}
for tier, (pin, pout) in PRICE.items():
    per = (mi * pin + mo * pout) / 1e6           # USD per instruction
    per_1k[tier] = round(per * 1000, 3)
    ir2r_once[tier] = round(per * len(ids), 3)    # 2349 ep, one rewrite each

out = {
    'mean_input_tokens_incl_overhead': round(mi, 1),
    'mean_output_tokens': round(mo, 1),
    'n_workload': len(ids),
    'flan_t5_base_local': {'per_1k_usd': 0.0, 'note': 'amortized GPU only; no API, offline, private'},
    'oracle_per_1k_usd_by_tier': per_1k,
    'ir2r_one_pass_total_usd_by_tier': ir2r_once,
    'source': 'token counts via flan-t5 tokenizer (ESTIMATE); pricing USD per 1M tokens (in,out)',
}
json.dump(out, open(f'{OUTDIR}/cost_table.json', 'w'), indent=2)
print(json.dumps(out, indent=2)); print('\nwrote', f'{OUTDIR}/cost_table.json')
