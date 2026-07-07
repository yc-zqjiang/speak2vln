#!/usr/bin/env python3
"""Waudby-Smith & Ramdas (2023) hedged-capital betting confidence bounds for the mean of
bounded [0,1] random variables — tight, variance-adaptive, no additive range term.

One-sided lower/upper confidence bounds at level delta (fixed-n, via running maximum of the
capital process => valid as a confidence sequence, hence also as a fixed-n bound).
"""
import math, statistics as st


def _lambdas(xs, delta, side):
    """Predictable betting fractions (WSR 'aGRAPA'-style): lambda_i from running mean/var, truncated."""
    n = len(xs)
    c = 0.5
    out = []
    s = 0.0           # running sum
    s2 = 0.0          # running sum of squares
    cnt = 0
    mu_hat = 0.5
    sig2 = 0.25
    for i in range(n):
        # predictable: use stats from samples < i
        base = math.sqrt(2 * math.log(1 / delta) / (sig2 * n)) if sig2 > 1e-12 else 0.0
        lam = min(c, base)
        out.append(lam)
        # update running stats AFTER choosing lambda_i
        x = xs[i]
        s += x; s2 += x * x; cnt += 1
        mu_hat = (s + 0.5) / (cnt + 1)                       # regularized running mean
        var = max(1e-8, (s2 - s * s / cnt) / cnt) if cnt > 1 else 0.25
        sig2 = (var * cnt + 0.25) / (cnt + 1)                # regularized running var
    return out


def _logcap_ge(xs, m, lams):
    """log of the max (over t) capital betting that mu > m (evidence X_i - m > 0)."""
    if m <= 0:
        return float('inf')
    if m >= 1:
        return -float('inf')
    logk = 0.0
    maxlog = -float('inf')
    for x, lam in zip(xs, lams):
        lam = min(lam, 0.999 / m)        # keep 1 + lam*(x-m) > 0  (x-m >= -m)
        term = 1.0 + lam * (x - m)
        if term <= 0:
            term = 1e-12
        logk += math.log(term)
        if logk > maxlog:
            maxlog = logk
    return maxlog


def wsr_lower(xs, delta, grid=400):
    """(1-delta) lower confidence bound on the mean of xs in [0,1]."""
    n = len(xs)
    if n == 0:
        return 0.0
    lams = _lambdas(xs, delta, 'lower')
    thresh = math.log(1 / delta)
    mu = sum(xs) / n
    # mu_L = largest m in (0, mu] with max_t capital(mu>m) >= 1/delta  => reject mu<=m => mu>m
    lo, hi = 0.0, mu
    # coarse-to-fine bisection: find sup{m: logcap_ge(m) >= thresh}
    for _ in range(40):
        mid = (lo + hi) / 2
        if _logcap_ge(xs, mid, lams) >= thresh:
            lo = mid          # can reject mu<=mid => push bound up
        else:
            hi = mid
    return lo


def wsr_upper(xs, delta, grid=400):
    """(1-delta) upper confidence bound on the mean of xs in [0,1] (reflect)."""
    return 1.0 - wsr_lower([1.0 - x for x in xs], delta, grid)


# ---- self-test vs Hoeffding / empirical-Bernstein on a couple of distributions ----
if __name__ == '__main__':
    def hoeff_lower(xs, d):
        n = len(xs); return sum(xs) / n - math.sqrt(math.log(1 / d) / (2 * n))

    def eb_lower(xs, d):
        n = len(xs); m = sum(xs) / n; V = st.variance(xs)
        return m - math.sqrt(2 * V * math.log(1 / d) / n) - 7 * math.log(1 / d) / (3 * (n - 1))

    import random
    random.seed(0)
    for p in [0.08, 0.5, 0.19]:
        xs = [1.0 if random.random() < p else 0.0 for _ in range(600)]
        d = 0.1
        print(f'Bernoulli p={p} n=600 mean={sum(xs)/600:.3f} delta=0.1  '
              f'Hoeff_L={hoeff_lower(xs,d):.3f}  EB_L={eb_lower(xs,d):.3f}  WSR_L={wsr_lower(xs,d):.3f}')
    # 3-point {0,0.5,1} like the rescaled net-benefit d
    xs = []
    for _ in range(600):
        r = random.random()
        xs.append(1.0 if r < 0.13 else (0.0 if r < 0.13 + 0.055 else 0.5))
    d = 0.1
    print(f'3-point(help .13/harm .055) n=600 mean={sum(xs)/600:.3f} -> NB={2*sum(xs)/600-1:+.3f}  '
          f'Hoeff_L_NB={2*hoeff_lower(xs,d)-1:+.3f}  EB_L_NB={2*eb_lower(xs,d)-1:+.3f}  WSR_L_NB={2*wsr_lower(xs,d)-1:+.3f}')
