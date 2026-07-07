#!/usr/bin/env python3
"""[KILL THE PAC CLAIM] empirical coverage of the CERTIN Certificate-2 procedure.

Proper distribution-free coverage simulation: take the user's empirical distribution over the 600
held-out episodes as GROUND TRUTH (true harm(lambda), true NB(lambda) known exactly on the 600).
Draw K calibration sets of size n_cal by sampling WITH REPLACEMENT (bootstrap = iid draws from the
truth). On each, run two-sided certification (WSR + Bonferroni); pick the max-coverage certified
lambda* and certified NB floor g*. A draw VIOLATES if the TRUE harm(lambda*) > alpha OR TRUE
NB(lambda*) < g*. The (1-delta) FWER guarantee requires per-draw violation rate <= delta.
"""
import sys, random, statistics as st
from scripts.novelty_substrate import USERS, get_table
from scripts.certin_cert2 import certify_user, SEED, DELTA

ALPHA = float(sys.argv[1]) if len(sys.argv) > 1 else 0.05
K = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
N_CAL = int(sys.argv[3]) if len(sys.argv) > 3 else 600
random.seed(12345)


def true_curve(rows):
    """exact harm(lambda) and NB(lambda) on the full set, as a function evaluable at any lambda."""
    n = len(rows)
    def f(lam):
        harm = sum(1 for r in rows if r['edit'] >= lam and r['raw'] == 1 and r['rewrite'] == 0) / n
        nb = sum((r['rewrite'] - r['raw']) for r in rows if r['edit'] >= lam) / n
        return harm, nb
    return f


def main():
    print(f'CERTIN Cert-2 COVERAGE: alpha={ALPHA} delta={DELTA} seed={SEED} K={K} n_cal={N_CAL} (bootstrap from 600=truth)')
    print(f'{"user":9s} {"%cert":>6s} {"viol%":>6s} {"harm>a%":>7s} {"nb<g%":>6s} {"mean_g*":>8s} {"mean_trueNB@lam*":>16s}')
    worst = 0.0
    for u in USERS:
        rows = get_table(u, SEED)
        truth = true_curve(rows)
        N = len(rows)
        ncert = nviol = nharm = nnb = 0
        gs, tnbs = [], []
        for _ in range(K):
            cal = [rows[random.randrange(N)] for _ in range(N_CAL)]   # bootstrap iid from truth
            certs = [r for r in certify_user(cal, ALPHA) if r['cert']]
            if not certs:
                continue
            ncert += 1
            best = max(certs, key=lambda r: r['cov'])
            lam, g = best['lam'], best['lb_nb']
            th, tnb = truth(lam)
            gs.append(g); tnbs.append(tnb)
            vh = th > ALPHA
            vn = tnb < g
            if vh: nharm += 1
            if vn: nnb += 1
            if vh or vn: nviol += 1
        if ncert:
            vr = 100 * nviol / ncert
            worst = max(worst, vr)
            print(f'{u:9s} {100*ncert/K:6.1f} {vr:6.2f} {100*nharm/ncert:7.2f} {100*nnb/ncert:6.2f} '
                  f'{100*st.mean(gs):8.2f} {100*st.mean(tnbs):16.2f}')
        else:
            print(f'{u:9s} {0.0:6.1f}   (never certified)')
    print(f'\nWorst per-user violation = {worst:.2f}%  (must be <= delta = {100*DELTA:.0f}%)  => '
          + ('PASS' if worst <= 100 * DELTA else 'FAIL'))


if __name__ == '__main__':
    main()
