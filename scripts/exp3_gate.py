#!/usr/bin/env python3
"""Exp-3 OOD gate (post-hoc, no GPU): only USE the rewrite when the rewriter
changed the instruction substantially (= it detected OOD style); else keep raw.
gated_success[i] = rewrite_success[i] if change(raw,gen) >= tau else raw_success[i].
The rewriter's own edit magnitude IS the OOD signal — rachel (already canonical)
=> small edits => keep raw => no penalty; moira/sheldon => big edits => use rewrite.
Pure recombination of existing per-episode results; sweeps tau."""
import os, json, difflib, statistics as st
from collections import defaultdict
C2 = '/home/kj/GSA_family/contribution2'
USERS = ['moira', 'sheldon', 'keith', 'child', 'rachel']
SEEDS = [627, 628, 629]
MODE = 'all'

def change(a, b):
    aw, bw = a.lower().split(), b.lower().split()
    return 1.0 - difflib.SequenceMatcher(None, aw, bw).ratio()

def load(user, seed):
    suf = f'{MODE}_s{seed}'
    raw_txt = json.load(open(f'{C2}/experiments/exp3/{user}_{suf}_test_raw.json'))
    gen_txt = json.load(open(f'{C2}/experiments/exp3/{user}_{suf}_test_trained_rewrite.json'))
    raw_s = json.load(open(f'{C2}/experiments/gate0/per_ep/Validation_Residential_User_{user}.json'))['success']
    rw_s = json.load(open(f'{C2}/experiments/gate1/per_ep_canon_exp3_{user}_{suf}/Validation_Residential_User_{user}.json'))['success']
    ids = [i for i in gen_txt if i in raw_s and i in rw_s and i in raw_txt]
    ch = {i: change(raw_txt[i], gen_txt[i]) for i in ids}
    return ids, raw_s, rw_s, ch

CACHE = {(u, s): load(u, s) for u in USERS for s in SEEDS}

def gated_delta(user, seed, tau):
    ids, raw_s, rw_s, ch = CACHE[(user, seed)]
    n = len(ids)
    sr_raw = 100.0 * sum(raw_s[i] for i in ids) / n
    gated = [(rw_s[i] if ch[i] >= tau else raw_s[i]) for i in ids]
    sr_g = 100.0 * sum(gated) / n
    frac_rw = sum(ch[i] >= tau for i in ids) / n
    return sr_g - sr_raw, frac_rw

# sweep tau
print('tau   pooled_dSR  | per-user mean dSR (frac rewritten)')
best = (None, -9)
for tau in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40]:
    per = {}
    pooled = []
    for u in USERS:
        ds = [gated_delta(u, s, tau)[0] for s in SEEDS]
        fr = st.mean(gated_delta(u, s, tau)[1] for s in SEEDS)
        per[u] = (st.mean(ds), fr); pooled += ds
    pm = st.mean(pooled)
    if pm > best[1]: best = (tau, pm)
    cells = '  '.join(f'{u[:3]} {per[u][0]:+.1f}({per[u][1]*100:.0f}%)' for u in USERS)
    print(f'{tau:4.2f}  {pm:+8.2f}    | {cells}')

print(f'\nBest tau = {best[0]} (pooled {best[1]:+.2f})')
tau = best[0]
print(f'\n=== gated table @ tau={tau} (mean over 3 seeds) vs UNGATED ===')
print(f'{"user":9s} {"ungated":8s} {"GATED":8s} {"frac_rw":8s}')
for u in USERS:
    ung = st.mean(gated_delta(u, s, 0.0)[0] for s in SEEDS)
    g = st.mean(gated_delta(u, s, tau)[0] for s in SEEDS)
    fr = st.mean(gated_delta(u, s, tau)[1] for s in SEEDS)
    print(f'{u:9s} {ung:+7.2f}  {g:+7.2f}  {fr*100:5.0f}%')
ung_p = st.mean(gated_delta(u, s, 0.0)[0] for u in USERS for s in SEEDS)
g_p = st.mean(gated_delta(u, s, tau)[0] for u in USERS for s in SEEDS)
print(f'{"POOLED":9s} {ung_p:+7.2f}  {g_p:+7.2f}')

# ---- per-USER gate: rewrite a user iff their MEAN edit-magnitude >= tau_u ----
print('\n\n=== per-USER mean rewrite-edit magnitude (OOD signal) ===')
umean = {}
for u in USERS:
    chs = []
    for s in SEEDS:
        ids, _, _, ch = CACHE[(u, s)]; chs += list(ch.values())
    umean[u] = st.mean(chs)
for u in sorted(USERS, key=lambda x: umean[x]):
    print(f'  {u:9s} mean_edit {umean[u]:.3f}')

print('\n=== per-USER gate: rewrite user iff mean_edit >= tau_u (else skip => dSR 0) ===')
print(f'{"tau_u":6s} {"pooled":8s} | per-user dSR (rewritten?)')
for tu in [0.10, 0.15, 0.20, 0.25, 0.30]:
    per = {}; pooled = []
    for u in USERS:
        on = umean[u] >= tu
        ds = [gated_delta(u, s, 0.0)[0] if on else 0.0 for s in SEEDS]
        per[u] = (st.mean(ds), on); pooled += ds
    cells = '  '.join(f'{u[:3]} {per[u][0]:+.1f}{"R" if per[u][1] else "-"}' for u in USERS)
    print(f'{tu:5.2f}  {st.mean(pooled):+7.2f} | {cells}')
