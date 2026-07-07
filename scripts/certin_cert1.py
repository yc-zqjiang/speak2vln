#!/usr/bin/env python3
"""CERTIN Certificate 1 — achievable-ceiling (recoverability) + the navigation-science anchors.

(1) RECOVERABILITY DECOMPOSITION: 2x2 of (Y_raw, Y_c) for reference canonicalizer c (the LLM oracle
    on disk). Robust(1,1)/Recoverable(0,1)/Fragile(1,0)/Irreducible(0,0). rho=P(Recoverable) is a
    distribution-free UPPER bound on the net benefit of ANY keep-or-apply-c gate at full coverage;
    always-apply attains rho-phi; selective headroom over always-apply = the fragile mass phi.
(2) ORACLE-NECESSITY BRITTLENESS: of SCFE's harm episodes (raw=1 -> rewrite=0), the fraction that
    STILL fail under the LLM ORACLE rewrite. High => harm is intrinsic to intervening on an already-
    handled instruction, not a rewriter defect => abstention (not 'buy a better rewriter') is needed.
(3) HELP-CONCENTRATION: median-edit split; the score works by concentrating HELP, not avoiding harm.
"""
import statistics as st
from scripts.novelty_substrate import USERS, SEEDS, get_table


def decomposition():
    print('=== Certificate 1: recoverability decomposition (reference c = LLM oracle) ===')
    print(f'{"user":9s} {"robust":>7s} {"RECOV rho":>9s} {"FRAG phi":>8s} {"IRRED":>7s} {"oracleΔ=rho-phi":>15s}')
    agg = {k: [] for k in ['rob', 'rho', 'phi', 'irr']}
    for u in USERS:
        rows = [r for r in get_table(u, SEEDS[0]) if r['oracle'] is not None]
        n = len(rows)
        rob = 100 * sum(1 for r in rows if r['raw'] == 1 and r['oracle'] == 1) / n
        rho = 100 * sum(1 for r in rows if r['raw'] == 0 and r['oracle'] == 1) / n
        phi = 100 * sum(1 for r in rows if r['raw'] == 1 and r['oracle'] == 0) / n
        irr = 100 * sum(1 for r in rows if r['raw'] == 0 and r['oracle'] == 0) / n
        for k, v in zip(agg, [rob, rho, phi, irr]):
            agg[k].append(v)
        print(f'{u:9s} {rob:7.2f} {rho:9.2f} {phi:8.2f} {irr:7.2f} {rho-phi:+15.2f}')
    print(f'{"POOLED":9s} {st.mean(agg["rob"]):7.2f} {st.mean(agg["rho"]):9.2f} {st.mean(agg["phi"]):8.2f} '
          f'{st.mean(agg["irr"]):7.2f} {st.mean(agg["rho"])-st.mean(agg["phi"]):+15.2f}')
    print('  rho = distribution-free ceiling for ANY input-repair-by-c gate at full coverage;')
    print('  always-apply gets rho-phi; SELECTIVE headroom over always-apply = phi (the fragile mass).')


def oracle_necessity():
    print('\n=== Oracle-necessity brittleness: SCFE harm episodes (raw=1->rw=0) that ALSO fail under the LLM oracle ===')
    tot_harm = tot_stillfail = 0
    for u in USERS:
        h = sf = 0
        for s in SEEDS:
            for r in get_table(u, s):
                if r['oracle'] is None:
                    continue
                if r['raw'] == 1 and r['rewrite'] == 0:      # SCFE harm episode
                    h += 1
                    if r['oracle'] == 0:                     # oracle ALSO fails
                        sf += 1
        tot_harm += h; tot_stillfail += sf
        print(f'  {u:9s} harm={h:4d}  still-fail-under-oracle={sf:4d}  ({100*sf/h:.1f}%)' if h else f'  {u:9s} no harm')
    print(f'  POOLED harm={tot_harm}  still-fail-under-oracle={tot_stillfail}  '
          f'({100*tot_stillfail/tot_harm:.1f}%)  -> abstention is necessary, not a better rewriter')


def help_concentration():
    print('\n=== Help-concentration: median-edit split (the score concentrates HELP, not avoids harm) ===')
    print(f'{"half":12s} {"net NB":>7s} {"help%":>6s} {"harm%":>6s}')
    for half in ['low-edit', 'high-edit']:
        nbs, helps, harms = [], [], []
        for u in USERS:
            for s in SEEDS:
                rows = get_table(u, s)
                med = st.median(r['edit'] for r in rows)
                sub = [r for r in rows if (r['edit'] < med if half == 'low-edit' else r['edit'] >= med)]
                n = len(rows)   # net benefit expressed per full population for comparability
                nbs.append(100 * sum(r['rewrite'] - r['raw'] for r in sub) / n)
                helps.append(100 * sum(1 for r in sub if r['raw'] == 0 and r['rewrite'] == 1) / n)
                harms.append(100 * sum(1 for r in sub if r['raw'] == 1 and r['rewrite'] == 0) / n)
        print(f'{half:12s} {st.mean(nbs):+7.2f} {st.mean(helps):6.2f} {st.mean(harms):6.2f}')


def multiwitness_irreducibility():
    """LLM-FREE certified-irreducible floor: a target failure is irreducible if NONE of the other
    4 personas' REAL (benchmark) raw instructions succeed on the same path. Uses only real persona
    instructions (not the Claude oracle) => synthetic-data-robust lower bound on the irreducible mass."""
    print('\n=== LLM-free multi-witness irreducibility (witnesses = other 4 personas REAL raw) ===')
    raw = {u: {r['id']: r['raw'] for r in get_table(u, SEEDS[0])} for u in USERS}
    ids = sorted(set.intersection(*[set(raw[u]) for u in USERS]))
    print(f'{"target":9s} {"#fail":>5s} {"irreducible":>11s} {"%fails":>7s} {"SR-recoverable":>14s}')
    for tgt in USERS:
        others = [u for u in USERS if u != tgt]
        fails = [i for i in ids if raw[tgt][i] == 0]
        irr = [i for i in fails if sum(raw[o][i] for o in others) == 0]
        print(f'{tgt:9s} {len(fails):5d} {len(irr):11d} {100*len(irr)/len(fails):6.1f}% '
              f'{100*(len(fails)-len(irr))/len(ids):13.2f} SR')


if __name__ == '__main__':
    decomposition()
    oracle_necessity()
    help_concentration()
    multiwitness_irreducibility()
