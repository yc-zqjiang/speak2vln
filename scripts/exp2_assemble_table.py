#!/usr/bin/env python3
"""Exp-2 table assembler: joins each rewriter arm's paired SR/McNemar (vs no-rewrite) with
the operational columns (latency / params / VRAM / $) into ONE comparison, so SCFE, the
LLM-oracle, and the on-robot small-LLM land on the same falsifiable table.

Inputs:
  NOREW   no-rewrite per-episode success (file or dir)            [required]
  ARMS    json manifest: [{"label":..,"per_ep":..,"model":..}]    [required]
          per_ep = a run_gate1.sh per_ep dir/file for that arm; model (optional) keys the ops join
  experiments/exp2/latency_<model>.json  (from exp2_latency.py)   [optional, auto-loaded]
  experiments/exp2/cost_table.json       (from exp2_costs.py)     [optional, auto-loaded]
Writes experiments/exp2/main_table.md (+ prints it).

  NOREW=experiments/exp3_official/per_ep_canon_moira_all_raw \
  ARMS=experiments/exp2/arms_moira.json python scripts/exp2_assemble_table.py
"""
import os, json, glob, math, sys
C2 = '/home/kj/GSA_family/contribution2'
EXP2 = f'{C2}/experiments/exp2'

def load_success(path):
    if os.path.isdir(path):
        cands = (sorted(glob.glob(os.path.join(path, 'Validation_*.json')))
                 or sorted(glob.glob(os.path.join(path, '*.json'))))
        path = cands[0]
    obj = json.load(open(path))
    if isinstance(obj, dict) and 'success' in obj and isinstance(obj['success'], dict):
        return obj['success']
    if isinstance(obj, dict) and len(obj) == 1:
        inner = next(iter(obj.values()))
        if isinstance(inner, dict) and 'per_ep_success' in inner:
            return inner['per_ep_success']
    return obj

def mcnemar(raw, arm):
    ids = sorted(set(raw) & set(arm)); n = len(ids)
    sr_raw = 100.0 * sum(int(raw[i]) for i in ids) / n
    sr_arm = 100.0 * sum(int(arm[i]) for i in ids) / n
    b = sum(1 for i in ids if int(arm[i]) == 1 and int(raw[i]) == 0)
    c = sum(1 for i in ids if int(arm[i]) == 0 and int(raw[i]) == 1)
    nd = b + c
    chi2 = (abs(b - c) - 1) ** 2 / nd if nd else 0.0
    p = math.erfc(math.sqrt(chi2 / 2)) if nd else 1.0
    return n, sr_raw, sr_arm, sr_arm - sr_raw, p

raw_s = load_success(os.environ['NOREW'])
arms = json.load(open(os.environ['ARMS']))
lat = {os.path.basename(f)[len('latency_'):-len('.json')]: json.load(open(f))
       for f in glob.glob(f'{EXP2}/latency_*.json')}
cost = json.load(open(f'{EXP2}/cost_table.json')) if os.path.exists(f'{EXP2}/cost_table.json') else {}

rows = []
for a in arms:
    arm_s = load_success(a['per_ep'])
    n, srr, sra, d, p = mcnemar(raw_s, arm_s)
    L = lat.get(a.get('model', ''), {})
    rows.append({'label': a['label'], 'n': n, 'dSR': d, 'p': p,
                 'params_M': L.get('params_M'), 'lat_p50': L.get('latency_ms_median'),
                 'lat_p95': L.get('latency_ms_p95'), 'vram_GB': L.get('peak_vram_GB')})

# --- SR + ops table ---
lines = ['| Method | n | ΔSR | McNemar p | params(M) | lat p50/p95 (ms) | VRAM(GB) |',
         '|---|---|---|---|---|---|---|']
for r in rows:
    lat_s = (f"{r['lat_p50']}/{r['lat_p95']}" if r['lat_p50'] is not None else '—')
    star = '*' if (r['p'] is not None and r['p'] < 0.05) else ''
    lines.append(f"| {r['label']} | {r['n']} | {r['dSR']:+.2f}{star} | {r['p']:.2g} | "
                 f"{r['params_M'] or '—'} | {lat_s} | {r['vram_GB'] or '—'} |")

# --- cost block ---
if cost:
    lines += ['', '**Cost** ($/1k instructions; flan-T5 local = $0, offline, private):']
    t = cost.get('oracle_per_1k_usd_by_tier', {})
    lines.append('| flan-T5 (SCFE) | ' + ' | '.join(f'{k} {v}' for k, v in t.items()) + ' |')
    if 'ir2r_one_pass_total_usd_by_tier' in cost:
        lines.append('IR2R one-pass oracle total: ' +
                     ', '.join(f'{k} ${v}' for k, v in cost['ir2r_one_pass_total_usd_by_tier'].items()))

out = '\n'.join(lines)
open(f'{EXP2}/main_table.md', 'w').write(out + '\n')
print(out); print('\nwrote', f'{EXP2}/main_table.md')
