#!/usr/bin/env python3
"""CERTIN Certificate 2 — two-sided, high-probability net-benefit certificate (the crux).

For the gate-threshold family G_lambda (rewrite iff score b(x) >= lambda, else keep raw),
certify simultaneously:   Harm(lambda) <= alpha   AND   NB(lambda) >= g
with probability >= 1 - delta over the calibration draw, distribution-free, finite-sample.

  Harm(lambda) = P(b>=lambda, Y_raw=1, Y_rw=0)            # new failures introduced (monotone down in lambda)
  NB(lambda)   = P(b>=lambda, Y_raw=0, Y_rw=1) - Harm     # net success gain over keep-raw (NON-monotone)

Method: per-threshold one-sided empirical-Bernstein UCB on Harm and LCB on NB; FWER over the
m thresholds x 2 constraints via Bonferroni at level delta/(2m) each. Intersection-union within a
threshold is automatic (we require BOTH bounds). Deploy = certified threshold of max coverage.

MAKE-OR-BREAK kill-line: for moira AND sheldon, some certified threshold must have NB floor > 0 at
delta=0.1. Else the two-sided headline is vacuous and the novelty reverts to one-sided (3/5).
"""
import math, statistics as st, sys
from scripts.novelty_substrate import USERS, get_table
from scripts.wsr import wsr_lower, wsr_upper

DELTA = 0.1
SEED = 627                  # single-seed certificate ("this rewriter"); robustness across seeds reported separately
GRID_Q = [i / 10 for i in range(0, 10)]   # 10 thresholds at quantiles of the score (coverage from 100% down)
BOUND = 'wsr'               # 'wsr' (tight betting) or 'eb' (empirical-Bernstein)


def eb_upper(xs, delta):
    """One-sided empirical-Bernstein UPPER bound on the mean, xs in [0,1] (Maurer-Pontil 2009)."""
    n = len(xs)
    if n == 0:
        return 1.0
    m = sum(xs) / n
    if n == 1:
        return min(1.0, m + math.sqrt(math.log(1 / delta) / 2))
    V = st.variance(xs)  # ddof=1
    return m + math.sqrt(2 * V * math.log(1 / delta) / n) + 7 * math.log(1 / delta) / (3 * (n - 1))


def eb_lower(xs, delta):
    """One-sided empirical-Bernstein LOWER bound on the mean, xs in [0,1]."""
    n = len(xs)
    if n == 0:
        return 0.0
    m = sum(xs) / n
    if n == 1:
        return max(0.0, m - math.sqrt(math.log(1 / delta) / 2))
    V = st.variance(xs)
    return m - math.sqrt(2 * V * math.log(1 / delta) / n) - 7 * math.log(1 / delta) / (3 * (n - 1))


def certify_user(rows, alpha, delta=DELTA):
    """Return list of per-threshold dicts with point + certified bounds + certify flag."""
    bs = sorted(r['edit'] for r in rows)
    n = len(rows)
    thr = sorted(set(bs[int(q * n)] for q in GRID_Q))   # data-quantile thresholds
    m = len(thr)
    # FWER over the m grid thresholds. Within a threshold the two one-sided tests form a Berger (1982)
    # intersection-union test, whose size is <= the per-component level (no within-threshold /2 split needed):
    # IUT mode -> delta/m per component; conservative baseline -> delta/(2m). Both valid; IUT is ~7% tighter.
    import os as _os
    dh = dn = (delta / m) if _os.environ.get('CERTIN_IUT') else (delta / (2 * m))
    out = []
    for lam in thr:
        applied = [r['edit'] >= lam for r in rows]
        cov = sum(applied) / n
        harm = [1.0 if (a and r['raw'] == 1 and r['rewrite'] == 0) else 0.0 for a, r in zip(applied, rows)]
        # d_i = (rw-raw) on the applied set, in {-1,0,1}; rescale to [0,1] for EB then map back
        u = [((r['rewrite'] - r['raw']) + 1) / 2 if a else 0.5 for a, r in zip(applied, rows)]
        harm_hat = sum(harm) / n
        nb_hat = (sum(2 * ui - 1 for ui in u)) / n
        if BOUND == 'wsr':
            ub_harm = wsr_upper(harm, dh)
            lb_nb = 2 * wsr_lower(u, dn) - 1
        else:
            ub_harm = eb_upper(harm, dh)
            lb_nb = 2 * eb_lower(u, dn) - 1
        cert = (ub_harm <= alpha) and (lb_nb > 0)
        out.append(dict(lam=lam, cov=cov, harm_hat=harm_hat, ub_harm=ub_harm,
                        nb_hat=nb_hat, lb_nb=lb_nb, cert=cert))
    return out


def main():
    alphas = [float(a) for a in sys.argv[1:]] or [0.05, 0.08, 0.10]
    tables = {u: get_table(u, SEED) for u in USERS}
    for alpha in alphas:
        print(f'\n================  alpha={alpha:.2f}  delta={DELTA}  seed={SEED}  ================')
        print(f'{"user":9s} {"best certified threshold (max coverage, NB floor>0)":52s}')
        for u in USERS:
            res = certify_user(tables[u], alpha)
            certs = [r for r in res if r['cert']]
            certs.sort(key=lambda r: -r['cov'])   # max coverage first
            if certs:
                b = certs[0]
                tag = (f'cov={b["cov"]*100:4.0f}%  harm_hat={b["harm_hat"]*100:4.1f}% (UB={b["ub_harm"]*100:4.1f}<={alpha*100:.0f})  '
                       f'NB_hat={b["nb_hat"]*100:+4.1f}  CERT floor={b["lb_nb"]*100:+4.1f} SR  [{len(certs)} thresholds certified]')
            else:
                # show why: best NB-floor among harm-ok thresholds
                harmok = [r for r in res if r['ub_harm'] <= alpha]
                if harmok:
                    bb = max(harmok, key=lambda r: r['lb_nb'])
                    tag = f'NONE.  best harm-ok NB floor = {bb["lb_nb"]*100:+.1f} SR (cov={bb["cov"]*100:.0f}%, nb_hat={bb["nb_hat"]*100:+.1f}) -> floor<=0'
                else:
                    tag = 'NONE.  no threshold meets harm<=alpha even at the UCB'
            print(f'{u:9s} {tag}')


if __name__ == '__main__':
    main()
