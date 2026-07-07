#!/usr/bin/env python3
"""Parse the filled participant forms back into realuser_responses.csv for ingest_realuser.py.
Tolerant to extra whitespace; needs the R01..R40 labels and 'Your version:' lines intact.
Usage: python scripts/parse_forms.py <filled_form1.md> [<filled_form2.md> ...]
       (or no args -> all experiments/realuser_study/filled/*.md|*.txt)"""
import os, sys, re, csv, glob, json

C2 = '/home/kj/GSA_family/contribution2'
ST = f'{C2}/experiments/realuser_study'
RMAP = json.load(open(f'{ST}/route_map.json'))     # R01 -> route_id
REVERSE = {2, 6, 8, 10, 11, 12, 13, 15}            # SBSOD negatively-keyed items


def parse_one(path):
    t = open(path, encoding='utf-8', errors='ignore').read()
    pid = (re.search(r'keep your answers together\):\**\s*([^\n_]{1,40})', t) or [None, None])[1]
    pid = (pid or os.path.splitext(os.path.basename(path))[0]).strip().strip('*_ ') or os.path.basename(path)
    land = (re.search(r'landmarks\s*/\s*turns\s*/\s*both:\**\s*([A-Za-z ]{2,20})', t) or [None, ''])[1].strip()
    persp = (re.search(r'step-by-step\s*/\s*map\s*/\s*both:\**\s*([A-Za-z\- ]{2,20})', t) or [None, ''])[1].strip()
    # SBSOD
    sb = {}
    for m in re.finditer(r'Q(\d{2})\s*\[1-7\]:\s*\**\s*([1-7])', t):
        sb[int(m.group(1))] = int(m.group(2))
    if len(sb) >= 10:
        vals = [(8 - v if k in REVERSE else v) for k, v in sb.items()]
        sbscore = round(sum(vals) / len(vals), 3)
    else:
        sbscore = ''
    # rewrites: split on '### Rnn' blocks
    rows = []
    blocks = re.split(r'(?m)^#{0,3}\s*R(\d{2})\b', t)
    # blocks = [pre, '01', body01, '02', body02, ...]
    for i in range(1, len(blocks), 2):
        rn = f'R{blocks[i]}'
        body = blocks[i + 1]
        m = re.search(r'Your version:\s*(.*?)(?=\n\s*\n|\Z|\n#{0,3}\s*R\d{2}\b|\nOriginal:)', body, re.S)
        rew = (m.group(1).strip() if m else '')
        rew = re.sub(r'\s+', ' ', rew).strip()
        if rn in RMAP and len(rew) >= 3:
            rows.append((RMAP[rn], rew))
    return pid, land, persp, sbscore, rows


def main():
    files = sys.argv[1:] or sorted(glob.glob(f'{ST}/filled/*.md') + glob.glob(f'{ST}/filled/*.txt'))
    if not files:
        print('no filled forms given/found (put them in experiments/realuser_study/filled/).'); return
    out = f'{ST}/realuser_responses.csv'
    n = 0
    with open(out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['participant_id', 'route_id', 'assigned_frame', 'rewrite_text',
                    'sbsod_score', 'pref_landmark', 'pref_perspective'])
        for path in files:
            pid, land, persp, sb, rows = parse_one(path)
            for rid, rew in rows:
                w.writerow([pid, rid, 'natural', rew, sb, land, persp]); n += 1
            print(f'  {os.path.basename(path)}: participant="{pid}" sbsod={sb} rewrites={len(rows)}/40 '
                  f'(pref: {land}/{persp})')
    print(f'wrote {n} rows -> {out}\nNext: python -m scripts.ingest_realuser')


if __name__ == '__main__':
    main()
