#!/usr/bin/env python3
"""Exp-1 quantitative rebuttal to "the transform is invertible by construction".
Characterizes how DIFFERENT the GenB styling (styledB) is from the Claude training
styling (styledA) that supervised the rewriter, on the same instr_ids. If styledB
has low lexical overlap with styledA and many florid tokens unseen in the rewriter's
training styling, yet SCFE still recovers SR (run_ir2r_eval_arm.sh scfeB), then the
recovery cannot be mere memorization of one generator's lexical map.

Env:
  STYLED_A  Claude training-styling json {id:text}  (default moira_styled_full.json)
  STYLED_B  GenB styling json {id:text}             (default moira_styledB_full.json)
  TRAIN_STYLE  the rewriter's training STYLED vocab source (default gate1 Residential_<P>_raw_600.json)
  PERSONA   default moira
"""
import os, json, re, difflib, statistics as st

C2 = '/home/kj/GSA_family/contribution3'
BASE = f'{C2}/experiments/ir2r_user'
P = os.environ.get('PERSONA', 'moira')
A = json.load(open(os.environ.get('STYLED_A', f'{BASE}/{P}_styled_full.json')))
B = json.load(open(os.environ.get('STYLED_B', f'{BASE}/{P}_styledB_full.json')))
TRAIN = os.environ.get('TRAIN_STYLE', f'{C2}/experiments/gate1/Residential_{P}_raw_600.json')
train_style = json.load(open(TRAIN))

toks = lambda s: re.findall(r"[a-z']+", s.lower())
STOP = set('the a an and to of in on at into through down up your you it is are go '
           'then turn left right straight walk move head toward towards past'.split())

# training-styling content vocabulary (what the rewriter actually saw)
train_vocab = set()
for t in train_style.values():
    train_vocab |= {w for w in toks(t) if w not in STOP}

ids = sorted(set(A) & set(B))
jacc, ratio, novel_rate = [], [], []
for i in ids:
    ta, tb = set(toks(A[i])), set(toks(B[i]))
    u = ta | tb
    jacc.append(len(ta & tb) / len(u) if u else 1.0)
    ratio.append(difflib.SequenceMatcher(None, A[i], B[i]).ratio())
    cb = [w for w in toks(B[i]) if w not in STOP]
    novel = [w for w in cb if w not in train_vocab]
    novel_rate.append(len(novel) / len(cb) if cb else 0.0)

def summ(name, xs):
    print(f'  {name:<34}: mean {st.mean(xs):.3f}  median {st.median(xs):.3f}  '
          f'p10 {sorted(xs)[len(xs)//10]:.3f}  p90 {sorted(xs)[9*len(xs)//10]:.3f}')

print(f'### invertibility report: styledA(Claude) vs styledB(GenB), persona={P}, n={len(ids)} ###')
summ('word Jaccard(A,B)', jacc)
summ('char SequenceMatcher ratio(A,B)', ratio)
summ('GenB content tokens NOVEL vs train', novel_rate)
lo = sum(1 for j in jacc if j <= 0.6)
print(f'\n  fraction with Jaccard(A,B) <= 0.6 : {100*lo/len(ids):.1f}%   (want high: surfaces differ)')
print(f'  mean novel-token rate              : {100*st.mean(novel_rate):.1f}%  (>=20% -> genuinely unseen vocab)')
print('\nKILL-LINE context: pair this with run_ir2r_eval_arm.sh scfeB recovery. PASS the '
      'circularity rebuttal iff scfeB-styledB >= +1.5 SR (p<0.05) WHILE Jaccard<=0.6 for most '
      'episodes and novel-token rate >= 20%. If SCFE only recovers when novel-token rate ~0, '
      'it is inverting its own generator -> circularity confirmed.')
