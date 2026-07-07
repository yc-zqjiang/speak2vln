#!/usr/bin/env python3
"""Gate-0 analysis: cross-user same-path SR spread (the kill-gate) + McNemar +
cheap bag-of-words user-id decodability (style-variance sanity).

Reads per_ep/Validation_{region}_User_{user}.json (written by valid()), pairs by
instr_id (identical path_ids across users), and decides PROCEED / KILL.

Decision rule (pre-registered, Innovation_directions.md):
  PROCEED iff cross-user same-path SR spread >= 2.0 SR (per region or pooled),
  with the spread concentrated on the ornate/technical users (moira/sheldon) low.
"""
import json, os, glob, math
from collections import defaultdict

PEDIR = os.environ.get('GATE0_PEDIR', '/home/kj/GSA_family/contribution2/experiments/gate0/per_ep')
ANNO = '/home/kj/GSA_family/contribution2/gr_duet_src/datasets/R2R/annotations/ESA_Dataset/Validation'
USERS = ['child', 'keith', 'moira', 'rachel', 'sheldon']
REGIONS = ['Residential', 'Non-residential']
SPREAD_BAR = 2.0

def load_region(region):
    succ = {}
    for u in USERS:
        p = os.path.join(PEDIR, f'Validation_{region}_User_{u}.json')
        if not os.path.exists(p):
            return None
        succ[u] = json.load(open(p))['success']
    return succ

def mcnemar(a, b, ids):
    # a,b: dict id->0/1 ; discordant pairs
    b_only = sum(1 for i in ids if a[i] == 1 and b[i] == 0)  # a success, b fail
    c_only = sum(1 for i in ids if a[i] == 0 and b[i] == 1)
    n = b_only + c_only
    if n == 0:
        return 0.0, 1.0, b_only, c_only
    chi2 = (abs(b_only - c_only) - 1) ** 2 / n  # continuity-corrected
    # p from chi2 with 1 dof
    p = math.erfc(math.sqrt(chi2 / 2))
    return chi2, p, b_only, c_only

def bow_userid_probe():
    """Cheap necessary-not-sufficient check: are the 5 users separable from raw
    instruction text? Multinomial Naive-Bayes user-id classifier in pure numpy
    (no sklearn). 50/50 split, report held-out accuracy."""
    import re
    texts, labels = [], []
    for region in REGIONS:
        for ui, u in enumerate(USERS):
            fp = os.path.join(ANNO, region, 'User', f'{u}.json')
            if not os.path.exists(fp):
                continue
            for it in json.load(open(fp))[:1200]:
                texts.append(it['instructions'][0].lower()); labels.append(ui)
    if not texts:
        return '(no text)'
    tok = [re.findall(r'[a-z]+', t) for t in texts]
    vocab = {}
    for toks in tok:
        for w in toks:
            if w not in vocab: vocab[w] = len(vocab)
    V, K = len(vocab), len(USERS)
    # deterministic 50/50 split by index parity
    tr = [i for i in range(len(tok)) if i % 2 == 0]
    te = [i for i in range(len(tok)) if i % 2 == 1]
    import numpy as np
    cw = np.ones((K, V))         # class-word counts (Laplace)
    cc = np.zeros(K)
    for i in tr:
        y = labels[i]; cc[y] += 1
        for w in tok[i]: cw[y, vocab[w]] += 1
    logp = np.log(cw / cw.sum(1, keepdims=True))
    logprior = np.log((cc + 1) / (cc.sum() + K))
    correct = 0
    for i in te:
        score = logprior.copy()
        for w in tok[i]: score += logp[:, vocab[w]]
        if int(np.argmax(score)) == labels[i]: correct += 1
    return f'{100.0*correct/len(te):.1f}% (chance 20.0%, n_test={len(te)}, |V|={V})'

def analyze_region(region):
    succ = load_region(region)
    if succ is None:
        print(f'[{region}] per-episode files missing, skip'); return None
    common = set(succ[USERS[0]])
    for u in USERS[1:]:
        common &= set(succ[u])
    common = sorted(common)
    n = len(common)
    sr = {u: 100.0 * sum(succ[u][i] for i in common) / n for u in USERS}
    order = sorted(USERS, key=lambda u: sr[u])
    worst, best = order[0], order[-1]
    spread = sr[best] - sr[worst]
    chi2, p, b, c = mcnemar(succ[best], succ[worst], common)
    print(f'\n===== {region}  (n={n} aligned paths) =====')
    for u in order:
        print(f'  {u:8s} SR {sr[u]:5.2f}')
    print(f'  SR spread (best-worst) = {spread:.2f}  [{best} - {worst}]')
    print(f'  McNemar {best} vs {worst}: chi2={chi2:.2f} p={p:.4g} (discordant {b} vs {c})')
    print(f'  GATE: spread {spread:.2f} {">=" if spread>=SPREAD_BAR else "<"} {SPREAD_BAR} '
          f'-> {"PASS" if spread>=SPREAD_BAR else "FAIL"}; '
          f'worst-users-ornate/technical: {"moira" in order[:2] or "sheldon" in order[:2]}')
    return {'region': region, 'n': n, 'sr': sr, 'spread': spread,
            'worst': worst, 'best': best, 'mcnemar_p': p}

def main():
    print('### Gate-0 analysis: cross-user same-path SR spread ###')
    res = [r for r in (analyze_region(rg) for rg in REGIONS) if r]
    # pooled
    if res:
        allsucc = {}
        common_all = None
        ok = True
        for region in REGIONS:
            s = load_region(region)
            if s is None:
                ok = False; break
            for u in USERS:
                allsucc.setdefault(u, {}).update(s[u])
        if ok:
            common = set(allsucc[USERS[0]])
            for u in USERS[1:]:
                common &= set(allsucc[u])
            common = sorted(common); n = len(common)
            sr = {u: 100.0*sum(allsucc[u][i] for i in common)/n for u in USERS}
            order = sorted(USERS, key=lambda u: sr[u])
            spread = sr[order[-1]] - sr[order[0]]
            print(f'\n===== POOLED (both regions, n={n}) =====')
            for u in order: print(f'  {u:8s} SR {sr[u]:5.2f}')
            print(f'  POOLED SR spread = {spread:.2f}  [{order[-1]} - {order[0]}]')
            print(f'  GATE: {"PASS" if spread>=SPREAD_BAR else "FAIL"} (bar {SPREAD_BAR})')
    print('\n--- secondary: BoW 5-way user-id decodability (style-variance sanity) ---')
    print('  ', bow_userid_probe())
    print('\nVERDICT: PROCEED to Gate-1 only if a region or pooled spread >= 2.0 SR '
          'AND moira/sheldon are among the lowest. Else KILL the language-style line.')

if __name__ == '__main__':
    main()
