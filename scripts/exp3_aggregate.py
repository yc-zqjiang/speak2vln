#!/usr/bin/env python3
"""Aggregate exp3 results.tsv into a per-user mean+-std DELTA table."""
import os, statistics as st
from collections import defaultdict
R='/home/kj/GSA_family/contribution3/experiments/exp3/results.tsv'
if not os.path.exists(R): print('no results yet'); raise SystemExit
rows=[l.strip().split('\t') for l in open(R) if l.strip()]
by=defaultdict(list)
for r in rows:
    user,mode,seed,n,sr_raw,sr_tr,delta,b,c,p=r
    by[user].append(float(delta))
print(f'{"user":9s} {"n_seeds":7s} {"mean_dSR":9s} {"std":6s} {"deltas"}')
alld=[]
for u in ['moira','sheldon','keith','child','rachel']:
    if u in by:
        ds=by[u]; alld+=ds
        m=st.mean(ds); s=st.pstdev(ds) if len(ds)>1 else 0.0
        print(f'{u:9s} {len(ds):<7d} {m:+8.2f}  {s:5.2f}  {[f"{x:+.2f}" for x in ds]}')
if alld:
    print(f'\nPOOLED over all user x seed (n={len(alld)}): mean {st.mean(alld):+.2f} SR, std {st.pstdev(alld):.2f}')
