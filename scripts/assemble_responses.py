#!/usr/bin/env python3
"""Assemble the LLM-extracted participant data (parse-realuser-forms workflow) into
realuser_responses.csv. Input json: {"results":[{participant_id, sbsod:[15 ints], pref_landmark,
pref_perspective, rewrites:[{route:'R01', text:'...'}]}, ...]}.
Usage: python scripts/assemble_responses.py <extracted.json>"""
import sys, json, csv, statistics as st

C2 = '/home/kj/GSA_family/contribution3'
ST = f'{C2}/experiments/realuser_study'
RMAP = json.load(open(f'{ST}/route_map.json'))            # R01 -> route_id
REVERSE = {2, 6, 8, 10, 11, 12, 13, 15}                   # SBSOD negatively-keyed (1-based)

data = json.load(open(sys.argv[1]))
results = data['results'] if 'results' in data else data
out = f'{ST}/realuser_responses.csv'
n = 0
with open(out, 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['participant_id', 'route_id', 'assigned_frame', 'rewrite_text',
                'sbsod_score', 'pref_landmark', 'pref_perspective'])
    for r in results:
        if r.get('error'):
            print(f'  {r.get("file")}: EXTRACTION FAILED'); continue
        pid = (r.get('participant_id') or r.get('file', 'p')).strip().strip('`*_ ')
        sb = r.get('sbsod', [])
        vals = [(8 - v if (i + 1) in REVERSE else v) for i, v in enumerate(sb) if isinstance(v, int) and 1 <= v <= 7]
        sbscore = round(st.mean(vals), 3) if len(vals) >= 10 else ''
        land = (r.get('pref_landmark') or '').strip()[:30]
        persp = (r.get('pref_perspective') or '').strip()[:30]
        nr = 0
        for rw in r.get('rewrites', []):
            lab = rw.get('route', '').strip().upper()
            txt = ' '.join((rw.get('text') or '').split())
            if lab in RMAP and len(txt) >= 3:
                w.writerow([pid, RMAP[lab], 'natural', txt, sbscore, land, persp]); n += 1; nr += 1
        print(f'  {pid:18s} sbsod={sbscore} ({len(vals)} items) rewrites={nr}/40  pref={land}/{persp}')
print(f'wrote {n} rows -> {out}')
