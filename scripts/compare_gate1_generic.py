#!/usr/bin/env python3
"""Generic Gate-1 compare for any (region, user).
Usage: python compare_gate1_generic.py REGION USER
  e.g.  python compare_gate1_generic.py Non-residential moira
Reads gate0 per_ep (raw success) + gate1 per_ep_canon_<REGION>_<USER> (canon success),
pairs on shared ids, McNemar, spatial-token faithfulness audit."""
import json, os, re, math, sys
REGION, USER = sys.argv[1], sys.argv[2]
BASE = '/home/kj/GSA_family/contribution3/experiments'
G0 = f'{BASE}/gate0/per_ep/Validation_{REGION}_User_{USER}.json'
G1 = f'{BASE}/gate1/per_ep_canon_{REGION}_{USER}/Validation_{REGION}_User_{USER}.json'
RAW = f'{BASE}/gate1/{REGION}_{USER}_raw_600.json'
CANON = f'{BASE}/gate1/{REGION}_{USER}_canon_600.json'
BAR = 1.5

raw_s = json.load(open(G0))['success']
canon_s = json.load(open(G1))['success']
ids = sorted(set(raw_s) & set(canon_s))
n = len(ids)
sr_raw = 100.0*sum(raw_s[i] for i in ids)/n
sr_canon = 100.0*sum(canon_s[i] for i in ids)/n
b = sum(1 for i in ids if canon_s[i]==1 and raw_s[i]==0)
c = sum(1 for i in ids if canon_s[i]==0 and raw_s[i]==1)
nd = b+c
chi2 = (abs(b-c)-1)**2/nd if nd else 0.0
p = math.erfc(math.sqrt(chi2/2)) if nd else 1.0
print(f'### Gate-1 strengthen: {REGION} / {USER} (n={n} paired) ###')
print(f'  SR raw   : {sr_raw:.2f}')
print(f'  SR canon : {sr_canon:.2f}')
print(f'  DELTA    : {sr_canon-sr_raw:+.2f} SR')
print(f'  McNemar: fixed {b} broke {c} chi2={chi2:.2f} p={p:.4g}')
print(f'  GATE(+{BAR}): {"PASS" if sr_canon-sr_raw>=BAR else "WEAK/FAIL"}')

DIRS=set('left right straight around forward backward'.split()); ORD=set('first second third fourth fifth'.split())
def toks(s): return re.findall(r'[a-z]+', s.lower())
if os.path.exists(RAW) and os.path.exists(CANON):
    raw=json.load(open(RAW)); canon=json.load(open(CANON)); dd=oo=ch=0
    for i in ids:
        if i in raw and i in canon:
            ch+=1; rt,ct=toks(raw[i]),toks(canon[i])
            if sum(ct.count(w) for w in DIRS)<sum(rt.count(w) for w in DIRS): dd+=1
            if sum(ct.count(w) for w in ORD)<sum(rt.count(w) for w in ORD): oo+=1
    print(f'  faithfulness (n={ch}): dropped-direction {dd} ({100*dd/max(1,ch):.1f}%), dropped-ordinal {oo} ({100*oo/max(1,ch):.1f}%)')
