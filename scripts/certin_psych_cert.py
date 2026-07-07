#!/usr/bin/env python3
"""Decisive test of the psychology-grounded score: does an interpretable, theory-grounded style score
(cross-fit logistic over spatial-cognition/register features) raise the CERTIN certified NB floor vs the
black-box edit-magnitude? Cross-fit (out-of-fold) so the score uses no test labels at scoring time."""
import numpy as np, statistics as st
from scripts.novelty_substrate import USERS, SEEDS, get_table
from scripts.certin_psych_probe import feats, FEATS
from scripts.certin_cert2 import certify_user

PS = ['verbosity','landmark_rate','ordinal_rate','mean_wordlen','polysyll_rate','type_token']


def psych_score_oof(rows):
    """out-of-fold logistic psych-score for each row (label = rewrite>raw on discriminative ones;
    fit on benefit signal, applied to all). 2-fold cross-fit keyed by index."""
    X = np.array([[feats(r['raw_text'])[f] for f in PS] for r in rows], float)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    X = np.hstack([(X - mu) / sd, np.ones((len(X), 1))])
    # weak benefit label for fitting: +1 if rewrite helps, 0 if hurts, 0.5 (ignore) if concordant
    y = np.array([1.0 if r['rewrite'] > r['raw'] else (0.0 if r['rewrite'] < r['raw'] else 0.5) for r in rows])
    keep = y != 0.5
    idx = np.arange(len(rows)); rng = np.random.RandomState(0); rng.shuffle(idx)
    half = len(idx) // 2
    folds = [idx[:half], idx[half:]]
    score = np.zeros(len(rows))
    for k in range(2):
        te = folds[k]; tr = folds[1 - k]
        trk = tr[keep[tr]]
        w = np.zeros(X.shape[1])
        for _ in range(400):
            p = 1 / (1 + np.exp(-X[trk] @ w)); g = X[trk].T @ (p - y[trk]) / len(trk) + 0.01 * w
            w -= 0.5 * g
        score[te] = X[te] @ w
    return score


print('certified NB floor: b=edit (black-box) vs b=psych (interpretable, theory-grounded, cross-fit)')
print(f'{"user":9s} {"alpha":5s} {"edit floor":>11s} {"psych floor":>12s}')
for u in USERS:
    rows = get_table(u, SEEDS[0])
    ps = psych_score_oof(rows)
    rows_e = rows
    rows_p = [{**r, 'edit': ps[i]} for i, r in enumerate(rows)]   # swap score -> psych
    for a in [0.05, 0.08]:
        def floor(rr):
            c = [x for x in certify_user(rr, a) if x['cert']]
            return max((x['lb_nb'] for x in c), default=None)
        fe, fp = floor(rows_e), floor(rows_p)
        fes = f'{fe*100:+.1f}' if fe is not None else 'no-cert'
        fps = f'{fp*100:+.1f}' if fp is not None else 'no-cert'
        mark = '  <-- psych higher' if (fp is not None and (fe is None or fp > fe)) else ''
        print(f'{u:9s} {a:5.2f} {fes:>11s} {fps:>12s}{mark}')
