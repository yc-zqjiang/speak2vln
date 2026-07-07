#!/usr/bin/env python3
"""Generic paired-McNemar comparison of any rewrite ARM vs a no-rewrite baseline,
on the SAME episode ids. Generalizes compare_gate1.py so every Gate-0 / Exp-2 /
Exp-3 arm is scored without editing hardcoded paths.

Reads two per-episode-success sources (each a file or a per_ep dir; a dir is
resolved to its single Validation_*.json / *.json; '{"success": {...}}' wrappers
are unwrapped automatically -- works for both run_gate1.sh dumps and gate0 per_ep).

Env:
  NOREW    no-rewrite per-episode success (file or dir)
  ARMPE    the arm's per-episode success (file or dir)
  BAR      pass threshold in SR points (default 1.5)
  LABEL    printed label (default = ARMPE basename)
  RAWTEXT  (optional) {id:text} raw styled instructions  } direction/ordinal
  ARMTEXT  (optional) {id:text} arm-rewritten text        } faithfulness audit

Usage:
  NOREW=experiments/exp3_official/per_ep_canon_moira_all_raw \
  ARMPE=experiments/gate1/per_ep_canon_Res_moira_paraphrase \
  python scripts/compare_arm_generic.py
"""
import json, os, re, math, glob, sys

def load_success(path):
    if os.path.isdir(path):
        cands = (sorted(glob.glob(os.path.join(path, 'Validation_*.json')))
                 or sorted(glob.glob(os.path.join(path, '*.json'))))
        if not cands:
            sys.exit(f'compare_arm_generic: no json found in dir {path}')
        path = cands[0]
    obj = json.load(open(path))
    if isinstance(obj, dict) and 'success' in obj and isinstance(obj['success'], dict):
        return obj['success']
    # IR2R results schema: {"<arm>": {"per_ep_success": {...}}}
    if isinstance(obj, dict) and len(obj) == 1:
        inner = next(iter(obj.values()))
        if isinstance(inner, dict) and 'per_ep_success' in inner:
            return inner['per_ep_success']
    return obj

NOREW = os.environ['NOREW']; ARMPE = os.environ['ARMPE']
BAR   = float(os.environ.get('BAR', '1.5'))
LABEL = os.environ.get('LABEL', os.path.basename(ARMPE.rstrip('/')))

raw_s = load_success(NOREW); arm_s = load_success(ARMPE)
ids = sorted(set(raw_s) & set(arm_s))
n = len(ids)
if not n:
    sys.exit('compare_arm_generic: 0 shared ids between NOREW and ARMPE')
sr_raw = 100.0 * sum(int(raw_s[i]) for i in ids) / n
sr_arm = 100.0 * sum(int(arm_s[i]) for i in ids) / n
b = sum(1 for i in ids if int(arm_s[i]) == 1 and int(raw_s[i]) == 0)  # arm fixed
c = sum(1 for i in ids if int(arm_s[i]) == 0 and int(raw_s[i]) == 1)  # arm broke
nd = b + c
chi2 = (abs(b - c) - 1) ** 2 / nd if nd else 0.0
p = math.erfc(math.sqrt(chi2 / 2)) if nd else 1.0
delta = sr_arm - sr_raw

print(f'### {LABEL}  (n={n} paired) ###')
print(f'  SR no-rewrite : {sr_raw:.2f}')
print(f'  SR arm        : {sr_arm:.2f}')
print(f'  DELTA         : {delta:+.2f} SR')
print(f'  McNemar       : fixed {b}, broke {c}, chi2={chi2:.2f}, p={p:.4g}')
print(f'  GATE (>= +{BAR}): {delta:+.2f} -> {"PASS" if delta >= BAR else "below"}'
      f'  | significant: {"yes" if p < 0.05 else "no"}')

# optional faithfulness audit (spatial-token preservation)
RAWTEXT, ARMTEXT = os.environ.get('RAWTEXT'), os.environ.get('ARMTEXT')
if RAWTEXT and ARMTEXT and os.path.exists(RAWTEXT) and os.path.exists(ARMTEXT):
    DIRS = set('left right straight around forward backward'.split())
    ORD  = set('first second third fourth fifth'.split())
    toks = lambda s: re.findall(r'[a-z]+', s.lower())
    rt = json.load(open(RAWTEXT)); at = json.load(open(ARMTEXT))
    dir_drop = ord_drop = checked = 0
    for i in ids:
        if i not in rt or i not in at: continue
        checked += 1
        r, a = toks(rt[i]), toks(at[i])
        if sum(a.count(w) for w in DIRS) < sum(r.count(w) for w in DIRS): dir_drop += 1
        if sum(a.count(w) for w in ORD)  < sum(r.count(w) for w in ORD):  ord_drop += 1
    if checked:
        print(f'\n--- faithfulness audit (n={checked}) ---')
        print(f'  dropped a direction token: {dir_drop} ({100*dir_drop/checked:.1f}%)')
        print(f'  dropped an ordinal token : {ord_drop} ({100*ord_drop/checked:.1f}%)')
