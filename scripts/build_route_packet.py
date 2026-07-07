#!/usr/bin/env python3
"""Build the Prolific route packet for the CERTIN real-user microset study.
Selects N_ROUTES IR2R held-out routes stratified by canonical-instruction length (variety of route
complexity), and writes (a) a {route_id: canonical_instruction} json for ingestion alignment and
(b) a Prolific-ready CSV (one row per route) the participant restyles. Deterministic (seeded)."""
import os, json, csv, random

C2 = '/home/kj/GSA_family/contribution3'
STD = f'{C2}/experiments/ir2r_user/ir2r_valunseen_standard.json'
OUT = f'{C2}/experiments/realuser_study'
N_ROUTES = int(os.environ.get('N_ROUTES', '40'))
random.seed(20260629)

d = json.load(open(STD))
items = [(k, v.strip()) for k, v in d.items() if 8 <= len(v.split()) <= 60]   # avoid degenerate/huge
items.sort(key=lambda kv: len(kv[1].split()))
# stratify into 4 length bands, sample evenly
bands = [items[i::4] for i in range(4)]
per = N_ROUTES // 4
picked = []
for b in bands:
    random.shuffle(b)
    picked += b[:per]
picked = picked[:N_ROUTES]
random.shuffle(picked)

os.makedirs(OUT, exist_ok=True)
routes = {k: v for k, v in picked}
json.dump(routes, open(f'{OUT}/realuser_routes.json', 'w'), indent=2)

with open(f'{OUT}/realuser_packet.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['route_id', 'canonical_instruction'])
    for k, v in picked:
        w.writerow([k, v])

wl = [len(v.split()) for _, v in picked]
print(f'wrote {len(picked)} routes -> {OUT}/realuser_routes.json + realuser_packet.csv')
print(f'word-len: min{min(wl)} mean{sum(wl)/len(wl):.0f} max{max(wl)}')
print('sample row:', picked[0])
