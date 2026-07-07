#!/usr/bin/env python3
"""Probe: do PSYCHOLOGY/SPATIAL-COGNITION-grounded interpretable style features beat the black-box
edit-magnitude (AUROC 0.59) as the CERTIN selection score b(x)? Grounded in route-direction psychology:
 - reference frame: egocentric/route vs allocentric/survey (Taylor & Tversky 1996; Levinson 2003)
 - landmark-based wayfinding & individual differences (Lawton 1994)
 - linguistic register / elaboration / politeness (Biber; Brown & Levinson)
If an interpretable axis (or a simple combination) predicts per-instruction navigator benefit better than
edit-magnitude, it is a stronger AND theory-grounded score; else the synthetic personas lack the axis.
"""
import statistics as st, re
from scripts.novelty_substrate import USERS, SEEDS, get_table

EGO = set('left right ahead forward forwards backward backwards behind front straight'.split())       # route/egocentric
ALLO = set('north south east west above below upper lower beyond opposite across'.split())             # survey/allocentric
LANDMARK = set('''door doorway hallway corridor room kitchen bedroom bathroom living stairs staircase
sofa couch settee chair table bed mirror painting picture window wall lamp rug runner counter island
fridge sink hall lobby foyer landing balcony closet cabinet shelf desk'''.split())
ORDINAL = set('first second third fourth fifth next then finally after before once'.split())
HEDGE = set('''please kindly maybe perhaps just a-bit gently slightly somewhat sort kind rather quite
careful carefully gracefully gently'''.split())
SYLL = re.compile(r'[aeiouy]+', re.I)


def feats(t):
    w = [x.strip('.,;:!?"\'').lower() for x in t.split()]
    w = [x for x in w if x]
    n = max(1, len(w))
    nsyl = lambda x: max(1, len(SYLL.findall(x)))
    return {
        'verbosity': len(w),
        'ego_rate': sum(x in EGO for x in w) / n,
        'allo_rate': sum(x in ALLO for x in w) / n,
        'landmark_rate': sum(x in LANDMARK for x in w) / n,
        'ordinal_rate': sum(x in ORDINAL for x in w) / n,
        'hedge_rate': sum(x in HEDGE for x in w) / n,
        'mean_wordlen': sum(len(x) for x in w) / n,
        'polysyll_rate': sum(nsyl(x) >= 3 for x in w) / n,     # elaboration / register
        'type_token': len(set(w)) / n,                          # lexical diversity
    }


def auroc(scores, labels):
    pairs = sorted(zip(scores, labels)); pos = sum(labels); neg = len(labels) - pos
    if pos == 0 or neg == 0: return float('nan')
    rank = [0]*len(pairs); i = 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]: j += 1
        r = (i+1+j)/2.0
        for k in range(i, j): rank[k] = r
        i = j
    sp = sum(rank[k] for k in range(len(pairs)) if pairs[k][1] == 1)
    return (sp - pos*(pos+1)/2)/(pos*neg)


FEATS = ['verbosity','ego_rate','allo_rate','landmark_rate','ordinal_rate','hedge_rate','mean_wordlen','polysyll_rate','type_token']

# 1) variation across personas (is there signal at all?)
print('=== per-persona mean of each interpretable feature (variation = signal) ===')
print(f'{"feat":13s} ' + ' '.join(f'{u[:4]:>7s}' for u in USERS) + '   spread')
permean = {f: {} for f in FEATS}
for f in FEATS:
    for u in USERS:
        vals = [feats(r['raw_text'])[f] for r in get_table(u, SEEDS[0])]
        permean[f][u] = st.mean(vals)
    sp = max(permean[f].values()) - min(permean[f].values())
    print(f'{f:13s} ' + ' '.join(f'{permean[f][u]:7.3f}' for u in USERS) + f'   {sp:.3f}')

# 2) per-instruction benefit AUROC vs edit (0.59 baseline), discriminative subset, abs(feature centered)
print('\n=== benefit-prediction AUROC (discriminative subset, pooled + per OOD user) vs edit-magnitude ===')
# canonical profile = rachel (already-canonical) mean; score = abs deviation from canonical (OOD distance)
canon = {f: permean[f]['rachel'] for f in FEATS}
recs = []
for u in USERS:
    for s in SEEDS:
        for r in get_table(u, s):
            if r['raw'] == r['rewrite']: continue
            fe = feats(r['raw_text'])
            recs.append({'u': u, 'y': 1 if r['rewrite'] > r['raw'] else 0, 'edit': r['edit'],
                         **{f: fe[f] for f in FEATS},
                         'dev': sum(abs(fe[f]-canon[f])/(abs(canon[f])+1e-6) for f in ['allo_rate','landmark_rate','hedge_rate','polysyll_rate','mean_wordlen'])})
y = [r['y'] for r in recs]
print(f'pooled discriminative n={len(recs)}')
for f in FEATS + ['dev', 'edit']:
    a = auroc([r[f] for r in recs], y)
    tag = '  <-- edit baseline' if f == 'edit' else ('  *BEATS edit*' if a > 0.59 else '')
    print(f'  AUROC[{f:13s}] = {a:.3f}{tag}')

# 3) decisive test: does a LEARNED combination (logistic regression, 5-fold CV) of psych features
#    -- alone, and added to edit -- beat edit alone? (numpy logistic; standardized features)
import numpy as np
def cv_auroc(cols):
    X = np.array([[r[c] for c in cols] for r in recs], float)
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    X = np.hstack([X, np.ones((len(X), 1))])
    yy = np.array(y, float)
    idx = np.arange(len(yy)); rng = np.random.RandomState(0); rng.shuffle(idx)
    folds = np.array_split(idx, 5)
    sc = np.zeros(len(yy))
    for k in range(5):
        te = folds[k]; tr = np.concatenate([folds[j] for j in range(5) if j != k])
        w = np.zeros(X.shape[1])
        for _ in range(300):
            p = 1/(1+np.exp(-X[tr]@w)); g = X[tr].T@(p-yy[tr])/len(tr) + 0.01*w
            w -= 0.5*g
        sc[te] = X[te]@w
    return auroc(list(sc), y)
PS = ['verbosity','landmark_rate','ordinal_rate','mean_wordlen','polysyll_rate','type_token','dev']
print('\n=== learned-combination CV-AUROC (the decisive test) ===')
print(f'  edit alone                : {cv_auroc(["edit"]):.3f}')
print(f'  psych features (combined) : {cv_auroc(PS):.3f}')
print(f'  edit + psych (combined)   : {cv_auroc(PS+["edit"]):.3f}   (must exceed edit-alone to add value)')