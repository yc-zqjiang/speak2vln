#!/usr/bin/env python3
"""Exp-3 navigator-FT: materialize a per-user TRAIN split = the GSA-R2R User-split
file restricted to the first N unique path_ids (the styled training paths 1-600),
path-DISJOINT from the held-out eval paths 601-1200. Output is a GSA-format list
(path_id/scan/instructions/instr_encodings) that construct_instrs() loads directly
via --gsa_train_file.

  REGION=Residential USER_=moira NTRAIN=600 python scripts/build_styled_train_split.py
"""
import os, json
C2 = '/home/kj/GSA_family/contribution3'
REGION = os.environ.get('REGION', 'Residential')
USER   = os.environ.get('USER_', os.environ.get('USER', 'moira'))
N      = int(os.environ.get('NTRAIN', '600'))
ANNO   = f'{C2}/gr_duet_src/datasets/R2R/annotations/ESA_Dataset/Validation/{REGION}/User'
OUTDIR = f'{C2}/experiments/baselines/ft_train'; os.makedirs(OUTDIR, exist_ok=True)
OUT    = f'{OUTDIR}/{REGION}_{USER}_train{N}.json'

d = json.load(open(f'{ANNO}/{USER}.json'))
seen, keep = [], []
for it in d:
    pid = it['path_id']
    if pid not in seen:
        if len(seen) >= N:
            continue
        seen.append(pid)
    keep.append(it)
# sanity: confirm encodings present (construct_instrs needs instr_encodings)
assert all('instr_encodings' in it and 'instructions' in it for it in keep), 'missing instr_encodings'
json.dump(keep, open(OUT, 'w'))
print(f'wrote {OUT}: {len(keep)} items over {len(seen)} unique paths (1-{N}); '
      f'eval stays on {N+1}-{2*N} (disjoint)')
