#!/usr/bin/env python3
"""Assemble the contribution-3 main results table (Residential, test paths 601-1200):
no-rewrite / SCFE / SCFE+OOD-gate / LLM-oracle ceiling, per user + pooled.
Pulls SCFE from results.tsv, no-rewrite & oracle from per-episode results.
contribution-1 soft-prompt is a CITED reference (other project), not recomputed."""
import os, json, difflib, statistics as st
from collections import defaultdict
C2 = '/home/kj/GSA_family/contribution3'
USERS = ['moira', 'sheldon', 'keith', 'child', 'rachel']
SEEDS = [627, 628, 629]
EXP, G0, G1 = f'{C2}/experiments/exp3', f'{C2}/experiments/gate0/per_ep', f'{C2}/experiments/gate1'

def jload(p): return json.load(open(p)) if os.path.exists(p) else None
def change(a, b): return 1.0 - difflib.SequenceMatcher(None, a.lower().split(), b.lower().split()).ratio()

# test ids per user (601-1200)
testids = {u: list(jload(f'{EXP}/{u}_all_s627_test_raw.json').keys()) for u in USERS}
raw_succ = {u: jload(f'{G0}/Validation_Residential_User_{u}.json')['success'] for u in USERS}

# no-rewrite absolute SR on the test ids
no_rw = {u: 100.0 * sum(raw_succ[u][i] for i in testids[u]) / len(testids[u]) for u in USERS}

# SCFE delta (mean,std over seeds) from results.tsv
scfe = defaultdict(list)
for l in open(f'{EXP}/results.tsv'):
    u, mode, seed, n, sr_raw, sr_tr, delta, b, c, p = l.split('\t')
    if mode == 'all': scfe[u].append(float(delta))
scfe_mean = {u: st.mean(scfe[u]) for u in USERS}
scfe_std = {u: st.pstdev(scfe[u]) for u in USERS}

# per-INSTRUCTION OOD gate: use the rewrite only if it changed the instruction
# substantially (>= TAU); else keep raw. Robust to the keith/rachel boundary that
# a per-user gate can't separate (both low-edit, opposite outcomes). Recombines
# existing per-episode results (no re-eval). Reports per-user gated ΔSR mean over seeds.
TAU = 0.05
umean = {}; gate_seeds = defaultdict(list)
for u in USERS:
    chs_all = []
    for s in SEEDS:
        rt = jload(f'{EXP}/{u}_all_s{s}_test_raw.json'); gt = jload(f'{EXP}/{u}_all_s{s}_test_trained_rewrite.json')
        rw = jload(f'{G1}/per_ep_canon_exp3_{u}_all_s{s}/Validation_Residential_User_{u}.json')
        if not (rt and gt and rw): continue
        rw_s = rw['success']; ids = [i for i in gt if i in raw_succ[u] and i in rw_s]
        ch = {i: change(rt[i], gt[i]) for i in ids}; chs_all += list(ch.values())
        sr_raw = 100.0 * sum(raw_succ[u][i] for i in ids) / len(ids)
        gated = [(rw_s[i] if ch[i] >= TAU else raw_succ[u][i]) for i in ids]
        gate_seeds[u].append(100.0 * sum(gated) / len(ids) - sr_raw)
    umean[u] = st.mean(chs_all) if chs_all else 0.0
gate = {u: st.mean(gate_seeds[u]) for u in USERS}

# LLM-oracle delta on the SAME test ids (if oracle eval per_ep exists)
oracle = {}
for u in USERS:
    pe = jload(f'{G1}/per_ep_canon_oracle_{u}/Validation_Residential_User_{u}.json')
    if pe:
        s = pe['success']; ids = [i for i in testids[u] if i in s]
        sr_o = 100.0 * sum(s[i] for i in ids) / len(ids)
        sr_r = 100.0 * sum(raw_succ[u][i] for i in ids) / len(ids)
        oracle[u] = sr_o - sr_r

def row(name, vals, fmt='{:+.2f}'):
    cells = ' | '.join(fmt.format(vals[u]) if u in vals and vals[u] is not None else '—' for u in USERS)
    mean = st.mean([vals[u] for u in USERS if u in vals and vals[u] is not None]) if vals else 0
    return f'| {name} | {cells} | {mean:+.2f} |'

print('### Contribution-3 main table — Residential, test paths 601-1200 (held-out) ###\n')
print('| Method | ' + ' | '.join(USERS) + ' | mean |')
print('|' + '---|' * (len(USERS) + 2))
print(row('No-rewrite (abs SR)', no_rw, '{:.2f}'))
print(row('SCFE ΔSR', scfe_mean))
print(row('SCFE+OOD-gate ΔSR', gate))
if oracle: print(row('LLM-oracle ΔSR (ceiling)', oracle))
print(f'\nSCFE per-seed std: ' + ', '.join(f'{u} ±{scfe_std[u]:.2f}' for u in USERS))
print(f'per-user mean edit (OOD signal): ' + ', '.join(f'{u} {umean[u]:.3f}' for u in USERS) + f'  [per-instruction gate tau={TAU}]')
if oracle:
    print('SCFE % of oracle ceiling: ' + ', '.join(f'{u} {100*scfe_mean[u]/oracle[u]:.0f}%' for u in USERS if oracle.get(u, 0) > 0.3))
print('\nReference (not recomputed): contribution-1 per-user style soft-prompt ~+3-6 SR ceiling [[contribution1-tta-ruled-out]].')
print(f'Pooled SCFE +{st.mean([x for u in USERS for x in scfe[u]]):.2f} ; SCFE+gate +{st.mean(list(gate.values())):.2f}'
      + (f' ; oracle +{st.mean(list(oracle.values())):.2f}' if oracle else ''))
