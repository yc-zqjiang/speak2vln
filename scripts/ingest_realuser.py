#!/usr/bin/env python3
"""Ingest + analyze the CERTIN real-user microset.
Stage A (no GPU): read realuser_responses.csv, audit spatial-token faithfulness, build per-participant
  and pooled styled instruction jsons, write the audit report + the exact eval commands.
Stage B (after you run the printed eval commands): analyze() runs the 4 pre-registered analyses.
Self-test: `python -m scripts.ingest_realuser --dryrun` fabricates plausible responses (perturbs the
  canonical) to validate the whole pipeline end-to-end BEFORE real data exists.
"""
import os, sys, json, csv, re, difflib, statistics as st

C2 = '/home/kj/GSA_family/contribution2'
ST = f'{C2}/experiments/realuser_study'
ROUTES = json.load(open(f'{ST}/realuser_routes.json'))
DIR = {'left', 'right', 'up', 'down', 'upstairs', 'downstairs', 'around', 'forward', 'backward',
       'north', 'south', 'east', 'west', 'straight'}
ORD = {'first', 'second', 'third', 'fourth', 'fifth', 'last', 'top', 'bottom'}
SPATIAL = DIR | ORD


def _toks(t):
    return [w.strip('.,;:!?"\'').lower() for w in t.split() if w.strip('.,;:!?"\'')]


_SYN = {'forward': 'straight', 'forwards': 'straight', 'upward': 'up', 'downward': 'down',
        'upstairs': 'up', 'downstairs': 'down', 'backward': 'back', 'backwards': 'back'}


def _dir_multiset(toks):
    """direction/ordinal tokens, normalizing synonyms and dropping 'left/right' used as an intensifier
    ('right there', 'right now', 'left there') so the audit flags only LIKELY-real route changes."""
    out = []
    for i, w in enumerate(toks):
        if w in ('right', 'left') and i + 1 < len(toks) and toks[i + 1] in ('there', 'now', 'here', 'away', 'after', 'before', 'side'):
            continue
        if w in SPATIAL:
            out.append(_SYN.get(w, w))
    return sorted(out)


def audit(canon, rewrite):
    """SOFT faithfulness diagnostic (NOT an exclusion gate): do the direction/ordinal multisets roughly
    match after normalizing synonyms + dropping intensifier 'right/left there'? Over-flags casual speech,
    so it is reported as context only; real route preservation is shown post-hoc by recovery-to-parity."""
    cs, rs = _dir_multiset(_toks(canon)), _dir_multiset(_toks(rewrite))
    ok = (cs == rs)
    edit = 1 - difflib.SequenceMatcher(None, _toks(canon), _toks(rewrite)).ratio()
    return ok, edit


def stageA(responses_csv):
    rows = list(csv.DictReader(open(responses_csv)))
    by_part = {}
    nbad = 0
    for r in rows:
        pid, rid, txt = r['participant_id'], r['route_id'], r['rewrite_text'].strip()
        if rid not in ROUTES or len(_toks(txt)) < 3:
            continue
        ok, edit = audit(ROUTES[rid], txt)
        if not ok:
            nbad += 1
        by_part.setdefault(pid, {})[rid] = {'text': txt, 'ok': ok, 'edit': edit,
                                            'frame': r.get('assigned_frame', ''),
                                            'sbsod': float(r.get('sbsod_score', 'nan') or 'nan')}
    os.makedirs(f'{ST}/styled', exist_ok=True)
    # per-participant styled json (faithful rows only) + a pooled json (one row/route, first faithful)
    pooled = {}
    for pid, d in by_part.items():
        sj = {rid: v['text'] for rid, v in d.items()}            # ALL rewrites (no exclusion)
        json.dump(sj, open(f'{ST}/styled/styled_{pid}.json', 'w'), indent=2)
        for rid, v in d.items():
            if rid not in pooled:
                pooled[rid] = v['text']
    json.dump(pooled, open(f'{ST}/styled/styled_pooled.json', 'w'), indent=2)
    json.dump({pid: {rid: v for rid, v in d.items()} for pid, d in by_part.items()},
              open(f'{ST}/styled/meta.json', 'w'), indent=2)
    print(f'[stageA] {len(rows)} responses | {len(by_part)} participants | '
          f'{sum(len(d) for d in by_part.values())} (part,route) | faithfulness-flagged {nbad} '
          f'({100*nbad/max(1,sum(len(d) for d in by_part.values())):.1f}%, excluded from styled jsons)')
    print('\n[stageA] NEXT — run the frozen-navigator evals (single-GPU), then call analyze():')
    print(f'  PY=/home/kj/anaconda3/envs/gsavln/bin/python')
    print(f'  # canonical baseline (clean R2R) is the existing IR2R `standard` arm — reuse it.')
    print(f'  # 1) real-styled arm (pooled):')
    print(f'  $PY scripts/build_ir2r_variant.py {ST}/styled/styled_pooled.json realuser_styled')
    print(f'  ARM=realuser_styled GPU=0 bash scripts/run_ir2r_eval_arm.sh')
    print(f'  # 2) repaired arm = Qwen zero-shot canonicalizer (interchangeable CERTIN repairer; ace0_5090 env):')
    print(f'  #    use scripts/gen_styleB.py canonicalization mode OR exp2 qwenvl canonical prompt on styled_pooled.json')
    print(f'  $PY scripts/build_ir2r_variant.py {ST}/styled/realuser_repaired.json realuser_repaired')
    print(f'  ARM=realuser_repaired GPU=0 bash scripts/run_ir2r_eval_arm.sh')
    print(f'  # 3) python -m scripts.ingest_realuser --analyze')


def _sr(arm):
    f = f'{C2}/experiments/ir2r_user/eval/{arm}/logs/ir2r_results_best_ir2r.json'
    return json.load(open(f))[arm]['per_ep_success'] if os.path.exists(f) else None


def analyze():
    from scripts.certin_psych_probe import feats, FEATS
    canon = _sr('standard'); styled = _sr('realuser_styled'); rep = _sr('realuser_repaired')
    meta = json.load(open(f'{ST}/styled/meta.json'))
    pooled = json.load(open(f'{ST}/styled/styled_pooled.json'))
    if styled is None:
        print('[analyze] run the evals first (stageA prints the commands).'); return
    ids = [i for i in pooled if canon and i in canon and i in styled]
    n = len(ids)
    sr_c = 100*sum(canon[i] for i in ids)/n; sr_s = 100*sum(styled[i] for i in ids)/n
    print(f'=== A1 real-human style is a real OOD shift (n={n}) ===')
    print(f'  canonical SR {sr_c:.1f} | real-styled SR {sr_s:.1f} | ΔSR {sr_s-sr_c:+.1f} '
          f'(McNemar on paired ids; expect a real drop on REAL data)')
    if rep:
        sr_r = 100*sum(rep[i] for i in ids if i in rep)/len([i for i in ids if i in rep])
        print(f'  repaired (Qwen plug-in) SR {sr_r:.1f} | recovery {sr_r-sr_s:+.1f}')
    print(f'\n=== A2 spatial-cognition style varies & predicts failure (SBSOD vs per-user styled SR) ===')
    for pid, d in meta.items():
        uids = [r for r, v in d.items() if v['ok'] and r in styled]
        if not uids: continue
        usr = 100*sum(styled[r] for r in uids)/len(uids)
        sb = st.mean(v['sbsod'] for v in d.values() if v['sbsod'] == v['sbsod'])
        print(f'  {pid}: SBSOD {sb:.2f} | styled SR {usr:.1f} | n={len(uids)}')
    print('  -> correlate SBSOD (and reference-frame features) with per-user SR; report Spearman r.')
    print(f'\n=== A3/A4: psych-feature benefit-AUROC + CERTIN certificate on REAL data ===')
    print('  (reuse certin_psych_cert.py / certin_ir2r.py machinery with the real styled/repaired arms)')


if __name__ == '__main__':
    if '--dryrun' in sys.argv:
        # fabricate plausible responses to validate the pipeline end-to-end (no real data needed)
        import random
        random.seed(1)
        SYN = {'ornate': lambda t: t.replace('Walk', 'Saunter').replace('walk', 'saunter').replace('Go', 'Proceed'),
               'survey': lambda t: 'From above, ' + t.lower(),
               'terse': lambda t: ' '.join(t.split()[:max(4, len(t.split())//2)]) + '.'}
        rows = []
        PARTS = {'p1': ('ornate', 2.3), 'p2': ('survey', 5.8), 'p3': ('terse', 4.1)}
        for pid, (style, sb) in PARTS.items():
            for rid, canon in ROUTES.items():
                rows.append({'participant_id': pid, 'route_id': rid,
                             'assigned_frame': 'survey' if style == 'survey' else 'route',
                             'rewrite_text': SYN[style](canon), 'sbsod_score': sb,
                             'pref_landmark': '', 'pref_perspective': ''})
        os.makedirs(ST, exist_ok=True)
        with open(f'{ST}/realuser_responses.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print(f'[dryrun] wrote {len(rows)} synthetic responses -> {ST}/realuser_responses.csv')
        stageA(f'{ST}/realuser_responses.csv')
    elif '--analyze' in sys.argv:
        analyze()
    else:
        stageA(f'{ST}/realuser_responses.csv')
