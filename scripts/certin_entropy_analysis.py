#!/usr/bin/env python3
"""GPU-A analysis: is the frozen navigator's action-ENTROPY on the raw rollout a stronger
behavioral confidence score b(x) than the text edit-magnitude?

Kill-line: entropy AUROC (predicting per-instruction benefit) must beat edit-magnitude (~0.606)
with a paired bootstrap CI excluding 0, AND raise the certified NB floor at fixed alpha. Else
declare text-only final (the certificate is valid for ANY score either way).
"""
import json, glob, random, statistics as st
from scripts.novelty_substrate import USERS, get_table
from scripts.certin_cert2 import certify_user

SEED_RW = 627
random.seed(7)
ED = 'experiments/certin_entropy'


def ent_map(tag, field='mean'):
    p = glob.glob(f'{ED}/per_ep_canon_{tag}/entropy.json')
    if not p:
        return None
    return {k: v[field] for k, v in json.load(open(p[0])).items()}


def auroc(scores, labels):
    pairs = sorted(zip(scores, labels)); pos = sum(labels); neg = len(labels) - pos
    if pos == 0 or neg == 0:
        return float('nan')
    rank = [0] * len(pairs); i = 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        r = (i + 1 + j) / 2.0
        for k in range(i, j):
            rank[k] = r
        i = j
    sp = sum(rank[k] for k in range(len(pairs)) if pairs[k][1] == 1)
    return (sp - pos * (pos + 1) / 2) / (pos * neg)


def main():
    # build pooled discriminative records with all candidate scores
    recs = []
    for u in USERS:
        re = ent_map(f'ent_{u}_raw'); we = ent_map(f'ent_{u}_rw')
        rmax = ent_map(f'ent_{u}_raw', 'max')
        if re is None:
            print(f'{u}: entropy not ready'); continue
        for r in get_table(u, SEED_RW):
            i = r['id']
            if i not in re:
                continue
            if r['raw'] == r['rewrite']:
                continue   # discriminative subset
            recs.append({
                'user': u, 'label': 1 if r['rewrite'] > r['raw'] else 0,
                'edit': r['edit'], 'ent_raw': re[i], 'ent_rawmax': rmax[i] if rmax else re[i],
                'ent_red': (re[i] - we[i]) if (we and i in we) else 0.0,
            })
    n = len(recs)
    y = [r['label'] for r in recs]
    sigs = ['edit', 'ent_raw', 'ent_rawmax', 'ent_red']
    print(f'pooled discriminative n={n}  (label=1 means rewriting HELPS)')
    base = {s: auroc([r[s] for r in recs], y) for s in sigs}
    for s in sigs:
        print(f'  AUROC[{s:10s}] = {base[s]:.4f}')

    # paired bootstrap CI of (entropy - edit) AUROC difference
    print('\npaired bootstrap (B=2000) of AUROC difference vs edit-magnitude:')
    B = 2000
    for s in ['ent_raw', 'ent_rawmax', 'ent_red']:
        diffs = []
        for _ in range(B):
            idx = [random.randrange(n) for _ in range(n)]
            ys = [y[k] for k in idx]
            de = auroc([recs[k]['edit'] for k in idx], ys)
            ds = auroc([recs[k][s] for k in idx], ys)
            if de == de and ds == ds:
                diffs.append(ds - de)
        diffs.sort()
        lo, hi = diffs[int(0.025 * len(diffs))], diffs[int(0.975 * len(diffs))]
        win = 'WINS (CI>0)' if lo > 0 else ('loses (CI<0)' if hi < 0 else 'n.s. (CI spans 0)')
        print(f'  {s:10s} ΔAUROC={base[s]-base["edit"]:+.4f}  95%CI=[{lo:+.4f},{hi:+.4f}]  {win}')

    # certified frontier with b = ent_raw vs edit, fixed alpha
    print('\ncertified NB floor: b=edit vs b=ent_raw (max-coverage certified, delta=0.1):')
    for u in USERS:
        re = ent_map(f'ent_{u}_raw')
        if re is None:
            continue
        rows = [r for r in get_table(u, SEED_RW) if r['id'] in re]
        rows_e = [{**r, 'edit': re[r['id']]} for r in rows]   # swap score -> entropy
        out = []
        for label, rr in [('edit', rows), ('entropy', rows_e)]:
            best = None
            for a in [0.05, 0.08]:
                certs = [c for c in certify_user(rr, a) if c['cert']]
                if certs:
                    b = max(certs, key=lambda c: c['cov'])
                    best = best or {}
                    best[a] = b['lb_nb'] * 100
            out.append((label, best))
        def fmt(b): return ' '.join(f'a{a}:{b[a]:+.1f}' for a in sorted(b)) if b else 'no-cert'
        print(f'  {u:9s} edit[{fmt(out[0][1])}]  entropy[{fmt(out[1][1])}]')


if __name__ == '__main__':
    main()
