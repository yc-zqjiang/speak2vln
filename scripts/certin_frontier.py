#!/usr/bin/env python3
"""CERTIN headline table: the certified two-sided frontier per user x harm-budget alpha.
For each (user, alpha): the deployable (max-coverage) certified threshold, its coverage, harm UCB,
point net-benefit, and the CERTIFIED net-benefit floor g* (>=0 guaranteed w.p. 1-delta). Contrast
with always-rewrite (current SCFE, no guarantee). Writes a markdown table to experiments/certin/."""
import os, statistics as st
from scripts.novelty_substrate import USERS, SEEDS, get_table
from scripts.certin_cert2 import certify_user, DELTA, SEED, BOUND

ALPHAS = [0.05, 0.08, 0.10]
OUT = 'experiments/certin'


def always_rewrite(rows):
    n = len(rows)
    nb = 100 * sum(r['rewrite'] - r['raw'] for r in rows) / n
    harm = 100 * sum(1 for r in rows if r['raw'] == 1 and r['rewrite'] == 0) / n
    return nb, harm


def main():
    os.makedirs(OUT, exist_ok=True)
    lines = []
    lines.append(f'# CERTIN certified two-sided frontier (delta={DELTA}, bound={BOUND}, seed={SEED})\n')
    lines.append('Always-rewrite = current SCFE (no guarantee). CERT cells: coverage / harm-UCB / **certified NB floor g\\***.\n')
    header = '| user | always-rw ΔSR (harm) | ' + ' | '.join(f'α={a:.2f}: cov / harmUB / **g\\*** ' for a in ALPHAS) + ' |'
    sep = '|' + '---|' * (2 + len(ALPHAS))
    lines.append(header); lines.append(sep)
    tables = {u: get_table(u, SEED) for u in USERS}
    for u in USERS:
        rows = tables[u]
        nb_aw, harm_aw = always_rewrite(rows)
        cells = [f'{u}', f'{nb_aw:+.1f} ({harm_aw:.1f}%)']
        for a in ALPHAS:
            certs = [r for r in certify_user(rows, a) if r['cert']]
            if certs:
                b = max(certs, key=lambda r: r['cov'])
                cells.append(f'{b["cov"]*100:.0f}% / {b["ub_harm"]*100:.1f}% / **{b["lb_nb"]*100:+.1f}**')
            else:
                cells.append('— (no cert)')
        lines.append('| ' + ' | '.join(cells) + ' |')
    txt = '\n'.join(lines) + '\n'
    print(txt)
    with open(f'{OUT}/frontier_table.md', 'w') as f:
        f.write(txt)
    print(f'[written {OUT}/frontier_table.md]')


if __name__ == '__main__':
    main()
