#!/usr/bin/env python3
"""Real-user microset analyses A1 (real human style is a real OOD shift) + A2 (sense-of-direction
predicts navigator failure). Reads the IR2R per-episode eval arms (standard = canonical baseline;
ru_pooled + ru_p1..ru_p5 = real-styled). A3/A4 (psych score, CERTIN cert) run after the repaired arm."""
import json, os, csv, math, statistics as st

C2 = '/home/kj/GSA_family/contribution2'
ST = f'{C2}/experiments/realuser_study'
ROUTES = set(json.load(open(f'{ST}/realuser_routes.json')))
MAN = json.load(open(f'{ST}/arm_manifest.json'))                 # arm -> participant id (or POOLED)
ROWS = list(csv.DictReader(open(f'{ST}/realuser_responses.csv')))
SB = {}
for r in ROWS:
    if r['sbsod_score']:
        SB[r['participant_id']] = float(r['sbsod_score'])


def per_ep(arm):
    f = f'{C2}/experiments/ir2r_user/eval/{arm}/logs/ir2r_results_best_ir2r.json'
    return json.load(open(f))[arm]['per_ep_success'] if os.path.exists(f) else None


def mcnemar(pairs):
    b = sum(1 for a, c in pairs if a == 1 and c == 0)   # canonical succeeds, styled fails
    c = sum(1 for a, cc in pairs if a == 0 and cc == 1)  # styled succeeds, canonical fails
    n = b + c
    if n == 0:
        return b, c, 1.0
    chi = (abs(b - c) - 1) ** 2 / n
    p = math.erfc(math.sqrt(chi / 2))
    return b, c, p


def spearman(xs, ys):
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); i = 0
        while i < len(v):
            j = i
            while j < len(v) and v[order[j]] == v[order[i]]: j += 1
            for k in range(i, j): r[order[k]] = (i + j - 1) / 2 + 1
            i = j
        return r
    rx, ry = rank(xs), rank(ys); n = len(xs)
    d2 = sum((a - b) ** 2 for a, b in zip(rx, ry))
    return 1 - 6 * d2 / (n * (n * n - 1)) if n > 1 else float('nan')


def main():
    canon = per_ep('standard')
    if canon is None:
        print('need the IR2R `standard` arm eval (canonical baseline).'); return
    ids = sorted(i for i in ROUTES if i in canon)
    print(f'=== A1: real human style is a real OOD shift (canonical vs real-styled, {len(ids)} routes) ===')
    sr_c = 100 * sum(canon[i] for i in ids) / len(ids)
    print(f'  canonical (clean R2R) SR = {sr_c:.1f}')
    # pooled across all participants (200 paired outcomes)
    allpairs = []
    peruser = {}
    for arm, pid in MAN.items():
        ps = per_ep(arm)
        if ps is None or arm == 'ru_pooled':
            continue
        pr = [(canon[i], ps[i]) for i in ids if i in ps]
        allpairs += pr
        srp = 100 * sum(c for _, c in pr) / len(pr)
        peruser[pid] = srp
        b, c, p = mcnemar(pr)
        print(f'    {pid:18s} styled SR {srp:5.1f}  ΔSR {srp-sr_c:+5.1f}  (canon→fail {b}, fail→canon {c})')
    b, c, p = mcnemar(allpairs)
    sr_pool = 100 * sum(cc for _, cc in allpairs) / len(allpairs)
    print(f'  POOLED real-styled SR {sr_pool:.1f} | ΔSR {sr_pool-sr_c:+.1f} | McNemar b={b} c={c} p={p:.2g} (n={len(allpairs)})')

    print('\n=== A2: sense-of-direction (SBSOD) predicts navigator failure ===')
    pts = [(SB[pid], peruser[pid]) for pid in peruser if pid in SB]
    for pid in peruser:
        print(f'  {pid:18s} SBSOD {SB.get(pid, float("nan")):.2f}  styled SR {peruser[pid]:.1f}')
    if len(pts) >= 3:
        xs, ys = zip(*pts)
        r = spearman(list(xs), list(ys))
        print(f'  Spearman(SBSOD, styled SR) = {r:+.3f}  (n={len(pts)}; SBSOD higher = WORSE sense of direction;'
              f' expect NEGATIVE r if worse-SOD users write harder-to-follow directions)')
    print('\n(A3 psych-score AUROC + A4 CERTIN certificate run after the Qwen-repaired arm is evaluated.)')


if __name__ == '__main__':
    main()
