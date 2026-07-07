#!/usr/bin/env python3
"""Shared POST-HOC substrate for the SCFE method-novelty work (zero GPU).

Joins, per (user, seed), every held-out episode's:
  - raw_success, rewrite_success, oracle_success  (0/1, from experiments/exp3_official/per_ep_canon_*)
  - raw_text, rewrite_text                        (from experiments/exp3/<user>_all_s<seed>_test_*.json)
  - edit_mag = 1 - difflib word-ratio(raw, rewrite)  (the current label-free OOD signal)

Validated: reproduces the official main-table (moira +7.83 / sheldon +5.28 / pooled +3.23,
oracle pooled +3.50) and id-alignment is clean (official arms share all 600 ids with the text files).

Import as a module (get_table / iter_users) or run directly to print a self-check + the edit-gate sweep.
"""
import json, glob, os, difflib, statistics as st

C2 = os.environ.get('C2', '/home/kj/GSA_family/contribution2')
EXP = f'{C2}/experiments/exp3_official'
TXT = f'{C2}/experiments/exp3'
USERS = ['moira', 'sheldon', 'keith', 'child', 'rachel']
SEEDS = [627, 628, 629]
# OOD-ness order (most -> least), from Gate-0 cross-user SR spread; used only for reporting.
OOD_ORDER = ['moira', 'sheldon', 'child', 'keith', 'rachel']


def _succ(arm):
    f = glob.glob(f'{EXP}/per_ep_canon_{arm}/*.json')
    return json.load(open(f[0]))['success'] if f else None


def edit_mag(a, b):
    """1 - word-level difflib ratio; 0 = identical, ->1 = heavily rewritten."""
    return 1.0 - difflib.SequenceMatcher(None, a.lower().split(), b.lower().split()).ratio()


def get_table(user, seed):
    """Return list of per-episode dicts for (user, seed), aligned on shared ids.
    Each row: id, raw, rewrite, oracle (may be None), raw_text, rewrite_text, edit."""
    raw = _succ(f'{user}_all_raw')
    rw = _succ(f'{user}_all_s{seed}_rewrite')
    ora = _succ(f'{user}_oracle')
    t_raw = json.load(open(f'{TXT}/{user}_all_s{seed}_test_raw.json'))
    t_rw = json.load(open(f'{TXT}/{user}_all_s{seed}_test_trained_rewrite.json'))
    ids = [i for i in raw if rw and i in rw and i in t_raw and i in t_rw]
    rows = []
    for i in ids:
        rows.append({
            'id': i,
            'raw': raw[i], 'rewrite': rw[i],
            'oracle': (ora[i] if ora and i in ora else None),
            'raw_text': t_raw[i], 'rewrite_text': t_rw[i],
            'edit': edit_mag(t_raw[i], t_rw[i]),
        })
    return rows


def iter_users(seeds=SEEDS):
    for u in USERS:
        for s in seeds:
            yield u, s, get_table(u, s)


def _selfcheck():
    print('=== self-check: official SCFE ΔSR (raw vs mean-of-3-seed rewrite) ===')
    pooled = []
    for u in USERS:
        deltas, n = [], None
        d_ora = None
        for s in SEEDS:
            rows = get_table(u, s)
            n = len(rows)
            deltas.append(100 * sum(r['rewrite'] - r['raw'] for r in rows) / n)
            if all(r['oracle'] is not None for r in rows):
                d_ora = 100 * sum(r['oracle'] - r['raw'] for r in rows) / n
        pooled += deltas
        sr_raw = 100 * sum(r['raw'] for r in get_table(u, SEEDS[0])) / n
        print(f'  {u:9s} n={n} raw={sr_raw:5.2f} SCFE Δ={st.mean(deltas):+5.2f}(±{st.pstdev(deltas):.2f}) '
              f'oracle Δ={d_ora:+5.2f}' if d_ora is not None else
              f'  {u:9s} n={n} raw={sr_raw:5.2f} SCFE Δ={st.mean(deltas):+5.2f}')
    print(f'  POOLED SCFE Δ = {st.mean(pooled):+.2f}   (expected +3.23)')

    print('\n=== current heuristic per-instruction edit-gate sweep (official arms) ===')
    print('  tau    pooled_dSR  | per-user mean dSR')
    for tau in [0.0, 0.05, 0.10, 0.15, 0.20, 0.30]:
        per, pooled = {}, []
        for u in USERS:
            ds = []
            for s in SEEDS:
                rows = get_table(u, s)
                n = len(rows)
                sr_raw = sum(r['raw'] for r in rows) / n
                sr_g = sum((r['rewrite'] if r['edit'] >= tau else r['raw']) for r in rows) / n
                ds.append(100 * (sr_g - sr_raw))
            per[u] = st.mean(ds); pooled += ds
        cells = '  '.join(f'{u[:3]} {per[u]:+.1f}' for u in USERS)
        print(f'  {tau:4.2f}  {st.mean(pooled):+8.2f}    | {cells}')


if __name__ == '__main__':
    _selfcheck()
