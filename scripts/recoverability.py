#!/usr/bin/env python3
"""Free (no-LLM) de-risking for SCFE: are the worst-user's failures STYLE-recoverable?
For each path the worst user (moira) FAILS, count how many of the other 4 users
SUCCEED on the SAME path. Many-others-succeed => failure is style-driven (a canonical
rewrite could plausibly fix it). Nobody-succeeds => genuinely hard path (unrecoverable).
This upper-bounds SCFE's realistic headroom on the worst user."""
import json, os
PEDIR = '/home/kj/GSA_family/contribution2/experiments/gate0/per_ep'
USERS = ['child', 'keith', 'moira', 'rachel', 'sheldon']
WORST = 'moira'
CANON = ['rachel', 'child']  # most canonical/standard phrasings

for region in ['Residential', 'Non-residential']:
    succ = {}
    ok = True
    for u in USERS:
        p = os.path.join(PEDIR, f'Validation_{region}_User_{u}.json')
        if not os.path.exists(p): ok = False; break
        succ[u] = json.load(open(p))['success']
    if not ok:
        print(f'[{region}] missing files'); continue
    common = sorted(set.intersection(*[set(succ[u]) for u in USERS]))
    others = [u for u in USERS if u != WORST]
    worst_fail = [i for i in common if succ[WORST][i] == 0]
    n_wf = len(worst_fail)
    # distribution of #others-succeeding on worst's failures
    buckets = {k: 0 for k in range(5)}
    canon_recover = 0   # >=1 canonical user succeeds
    strong_recover = 0  # >=3 of 4 others succeed
    for i in worst_fail:
        k = sum(succ[o][i] for o in others)
        buckets[k] += 1
        if any(succ[c][i] == 1 for c in CANON): canon_recover += 1
        if k >= 3: strong_recover += 1
    n = len(common)
    print(f'\n===== {region} (n={n}, {WORST} SR={100*sum(succ[WORST][i] for i in common)/n:.1f}) =====')
    print(f'  {WORST} fails {n_wf} paths ({100*n_wf/n:.1f}%)')
    print(f'  of those failures, #-of-4-other-users that SUCCEED:')
    for k in range(5):
        print(f'    {k}/4 others succeed: {buckets[k]:5d}  ({100*buckets[k]/n_wf:.1f}% of fails)')
    print(f'  >=1 canonical user (rachel/child) succeeds on the failure: '
          f'{canon_recover} ({100*canon_recover/n_wf:.1f}% of fails) '
          f'= {100*canon_recover/n:.2f} SR of STYLE-recoverable headroom')
    print(f'  >=3/4 others succeed (clearly style): {strong_recover} '
          f'({100*strong_recover/n_wf:.1f}% of fails) = {100*strong_recover/n:.2f} SR strong-recoverable')
    genuinely_hard = buckets[0]
    print(f'  0/4 others succeed (genuinely hard path, NOT style): {genuinely_hard} '
          f'({100*genuinely_hard/n_wf:.1f}% of fails)')
