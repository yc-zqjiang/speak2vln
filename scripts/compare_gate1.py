#!/usr/bin/env python3
"""Gate-1 verdict: did canonical rewriting of moira's instructions recover SR?
Pairs raw-moira success (Gate-0) vs canon-moira success (Gate-1) on the SAME ids,
runs McNemar, and audits rewrite faithfulness (spatial-token preservation)."""
import json, os, re, math
G0 = '/home/kj/GSA_family/contribution3/experiments/gate0/per_ep/Validation_Residential_User_moira.json'
G1 = '/home/kj/GSA_family/contribution3/experiments/gate1/per_ep_canon/Validation_Residential_User_moira.json'
RAW = '/home/kj/GSA_family/contribution3/experiments/gate1/moira_raw_600.json'
CANON = '/home/kj/GSA_family/contribution3/experiments/gate1/moira_canon_600.json'
BAR = 1.5

raw_s = json.load(open(G0))['success']
canon_s = json.load(open(G1))['success']
ids = sorted(set(raw_s) & set(canon_s))
n = len(ids)
sr_raw = 100.0 * sum(raw_s[i] for i in ids) / n
sr_canon = 100.0 * sum(canon_s[i] for i in ids) / n
b = sum(1 for i in ids if canon_s[i] == 1 and raw_s[i] == 0)  # canon fixed
c = sum(1 for i in ids if canon_s[i] == 0 and raw_s[i] == 1)  # canon broke
nd = b + c
chi2 = (abs(b - c) - 1) ** 2 / nd if nd else 0.0
p = math.erfc(math.sqrt(chi2 / 2)) if nd else 1.0

print(f'### Gate-1: canonical rewrite recovery (n={n} paired moira Residential) ###')
print(f'  SR raw moira     : {sr_raw:.2f}')
print(f'  SR canon rewrite : {sr_canon:.2f}')
print(f'  DELTA            : {sr_canon - sr_raw:+.2f} SR')
print(f'  McNemar: canon-fixed {b}, canon-broke {c}, chi2={chi2:.2f} p={p:.4g}')
print(f'  GATE: delta {sr_canon-sr_raw:+.2f} {">=" if sr_canon-sr_raw>=BAR else "<"} +{BAR} '
      f'-> {"PASS" if sr_canon-sr_raw>=BAR else "FAIL"}')

# faithfulness audit: spatial tokens preserved?
DIRS = set('left right straight around forward backward'.split())
ORD = set('first second third fourth fifth'.split())
def toks(s): return re.findall(r'[a-z]+', s.lower())
raw = json.load(open(RAW)); canon = json.load(open(CANON)) if os.path.exists(CANON) else {}
dir_drop = ord_drop = 0; checked = 0
for i in ids:
    if i not in raw or i not in canon: continue
    checked += 1
    rt, ct = toks(raw[i]), toks(canon[i])
    dr = sum(rt.count(w) for w in DIRS); dc = sum(ct.count(w) for w in DIRS)
    orr = sum(rt.count(w) for w in ORD); oc = sum(ct.count(w) for w in ORD)
    if dc < dr: dir_drop += 1
    if oc < orr: ord_drop += 1
print(f'\n--- faithfulness audit (n={checked}) ---')
print(f'  rewrites that DROPPED a direction token (left/right/...): {dir_drop} ({100*dir_drop/max(1,checked):.1f}%)')
print(f'  rewrites that DROPPED an ordinal token (first/second/...): {ord_drop} ({100*ord_drop/max(1,checked):.1f}%)')
print('\nVERDICT: PROCEED to Exp-3 (train the rewriter) iff delta >= +1.5 SR AND '
      'no systematic spatial-token loss. Else reconsider.')
