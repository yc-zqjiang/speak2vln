#!/usr/bin/env python3
"""Exp-3 verdict: did the TRAINED (leave-one-user-out) rewriter recover SR on the
held-out user's FRESH paths? Pairs raw success (Gate-0) vs trained-rewrite success
on the same fresh ids. Usage: HELDOUT=moira python scripts/exp3_compare.py"""
import os, json, math, re
C2 = '/home/kj/GSA_family/contribution3'
HELDOUT = os.environ.get('HELDOUT', 'moira')
MODE = os.environ.get('MODE', 'louo')
SEED = int(os.environ.get('SEED', '627'))
SUF = f'{MODE}_s{SEED}'
RAW0 = f'{C2}/experiments/gate0/per_ep/Validation_Residential_User_{HELDOUT}.json'
TR = f'{C2}/experiments/gate1/per_ep_canon_exp3_{HELDOUT}_{SUF}/Validation_Residential_User_{HELDOUT}.json'
RAWTXT = f'{C2}/experiments/exp3/{HELDOUT}_{SUF}_test_raw.json'
GENTXT = f'{C2}/experiments/exp3/{HELDOUT}_{SUF}_test_trained_rewrite.json'
BAR = 1.5

raw_s = json.load(open(RAW0))['success']
tr_s = json.load(open(TR))['success']
ids = sorted(set(tr_s) & set(raw_s))
n = len(ids)
sr_raw = 100.0*sum(raw_s[i] for i in ids)/n
sr_tr = 100.0*sum(tr_s[i] for i in ids)/n
b = sum(1 for i in ids if tr_s[i]==1 and raw_s[i]==0)
c = sum(1 for i in ids if tr_s[i]==0 and raw_s[i]==1)
nd=b+c; chi2=(abs(b-c)-1)**2/nd if nd else 0; p=math.erfc(math.sqrt(chi2/2)) if nd else 1
RESULTS = f'{C2}/experiments/exp3/results.tsv'
with open(RESULTS, 'a') as f:
    f.write(f'{HELDOUT}\t{MODE}\t{SEED}\t{n}\t{sr_raw:.2f}\t{sr_tr:.2f}\t{sr_tr-sr_raw:+.2f}\t{b}\t{c}\t{p:.4g}\n')
print(f'### Exp-3: TRAINED rewriter held-out={HELDOUT} MODE={MODE} SEED={SEED}, FRESH paths (n={n}) ###')
print(f'  SR raw {HELDOUT}        : {sr_raw:.2f}')
print(f'  SR trained-rewrite   : {sr_tr:.2f}')
print(f'  DELTA                : {sr_tr-sr_raw:+.2f} SR')
print(f'  McNemar: fixed {b} broke {c} chi2={chi2:.2f} p={p:.4g}')
print(f'  GATE(+{BAR}): {"PASS" if sr_tr-sr_raw>=BAR else "WEAK/FAIL"}')
print(f'  (reference: LLM-oracle ceiling on paths 1-600 was +6.33; this is a TRAINED model on DISJOINT 601-1200)')

DIRS=set('left right straight around forward backward up down'.split()); ORD=set('first second third fourth fifth'.split())
def toks(s): return re.findall(r'[a-z]+', s.lower())
if os.path.exists(RAWTXT) and os.path.exists(GENTXT):
    raw=json.load(open(RAWTXT)); gen=json.load(open(GENTXT)); dd=oo=ch=0
    for i in ids:
        if i in raw and i in gen:
            ch+=1; rt,gt=toks(raw[i]),toks(gen[i])
            if sum(gt.count(w) for w in DIRS)<sum(rt.count(w) for w in DIRS): dd+=1
            if sum(gt.count(w) for w in ORD)<sum(rt.count(w) for w in ORD): oo+=1
    print(f'  faithfulness (n={ch}): dropped-direction {dd} ({100*dd/max(1,ch):.1f}%), dropped-ordinal {oo} ({100*oo/max(1,ch):.1f}%)')
