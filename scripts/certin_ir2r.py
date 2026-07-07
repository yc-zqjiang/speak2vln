#!/usr/bin/env python3
"""CERTIN generalization to IR2R = a DIFFERENT navigator (best_ir2r reproduction) + DIFFERENT
benchmark + (styledB) a DIFFERENT styling generator (Qwen, not Claude = synthetic-data shield).
Tests the [KILL THE GENERALIZATION HEADLINE] kill-line: the full two-sided certificate must stay
valid (selected threshold harm<=alpha, certified NB floor) on a non-GSA-R2R, non-GR-DUET instance.

raw = styled (the shifted input the frozen IR2R nav reads); rewrite = scfe; score b = edit-magnitude.
n=2349 (>> GSA-R2R's 600 per user) so the certified floors are tight.
"""
import json, statistics as st
from scripts.novelty_substrate import edit_mag
from scripts.certin_cert2 import certify_user, DELTA

IR = 'experiments/ir2r_user'


def per_ep(arm):
    d = json.load(open(f'{IR}/eval/{arm}/logs/ir2r_results_best_ir2r.json'))
    return d[list(d)[0]]['per_ep_success']


def build_rows(raw_arm, rw_arm, raw_txt_f, rw_txt_f):
    raw, rw = per_ep(raw_arm), per_ep(rw_arm)
    rt = json.load(open(f'{IR}/{raw_txt_f}'))
    wt = json.load(open(f'{IR}/{rw_txt_f}'))
    ids = [i for i in raw if i in rw and i in rt and i in wt]
    return [{'id': i, 'raw': raw[i], 'rewrite': rw[i], 'oracle': None,
             'raw_text': rt[i], 'rewrite_text': wt[i], 'edit': edit_mag(rt[i], wt[i])} for i in ids]


def report(name, rows):
    n = len(rows)
    sr_raw = 100 * sum(r['raw'] for r in rows) / n
    sr_rw = 100 * sum(r['rewrite'] for r in rows) / n
    rho = 100 * sum(1 for r in rows if r['raw'] == 0 and r['rewrite'] == 1) / n   # recoverable
    phi = 100 * sum(1 for r in rows if r['raw'] == 1 and r['rewrite'] == 0) / n   # fragile = harm at full cov
    print(f'\n===== IR2R {name}: n={n}  styled(raw) SR={sr_raw:.2f}  scfe(rw) SR={sr_rw:.2f}  '
          f'always-rw ΔSR={sr_rw-sr_raw:+.2f} (ρ={rho:.2f} recover − φ={phi:.2f} harm) =====')
    print(f'{"alpha":6s} {"cert?":5s} {"cov":>5s} {"harmUB":>7s} {"NB_hat":>7s} {"CERT floor g*":>13s}')
    for a in [0.03, 0.05, 0.08]:
        certs = [r for r in certify_user(rows, a) if r['cert']]
        if certs:
            b = max(certs, key=lambda r: r['cov'])
            print(f'{a:6.2f} {"YES":5s} {b["cov"]*100:4.0f}% {b["ub_harm"]*100:6.1f}% {b["nb_hat"]*100:+6.1f} '
                  f'{b["lb_nb"]*100:+12.1f} SR')
        else:
            # full-coverage (always-rewrite) two-sided check
            res = certify_user(rows, a)
            full = max(res, key=lambda r: r['cov'])
            print(f'{a:6.2f} {"no":5s} {full["cov"]*100:4.0f}% {full["ub_harm"]*100:6.1f}% {full["nb_hat"]*100:+6.1f} '
                  f'{full["lb_nb"]*100:+12.1f} SR (max-cov shown)')


if __name__ == '__main__':
    import os
    print(f'CERTIN @ IR2R (frozen best_ir2r navigator, delta={DELTA})')
    report('STYLE shift, Claude (styled->scfe)', build_rows('styled', 'scfe', 'moira_styled_full.json', 'moira_scfe_full.json'))
    report('STYLE shift, Qwen / synthetic-shield (styledB->scfeB)',
           build_rows('styledB', 'scfeB', 'moira_styledB_full.json', 'moira_scfeB_full.json'))
    if os.path.exists(f'{IR}/eval/denoised/logs/ir2r_results_best_ir2r.json'):
        report('NON-STYLE shift, ASR/typo noise (noised->denoised)',
               build_rows('noised', 'denoised', 'ir2r_noised_full.json', 'ir2r_denoised_full.json'))
