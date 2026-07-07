#!/usr/bin/env python3
"""Materialize the IR2R (Iterative R2R) dataset inside the GR-DUET datasets tree.

IR2R = the standard R2R episodes grouped into per-scene *tours* (ordered
sequences of episodes navigated iteratively with persistent memory). The tour
ordering comes from the official IVLN release (tours_iVLN.json); the encoded
annotations come from GR-DUET's pretrain_map/R2R_<split>_enc.jsonl (already
one record per instruction); raw instruction text comes from R2R_<split>.json.

This script joins them into self-contained per-tour JSON files:

    datasets/IR2R/ir2r_<split>.json = {
        split, num_scenes, num_tours, num_episodes, avg_episodes_per_tour,
        tours: [ {tour_id, scan, episodes:[ {instr_id, path_id, scan, path,
                   heading, instr_encoding, instruction}, ... ]}, ... ]
    }

It asserts the tour<->annotation join is 100% complete (every tour episode id
resolves to an encoded annotation), which is the load-bearing fact for the
GR-DUET IR2R reproduction.

Run from GR-DUET/map_nav_src:  python scripts/build_ir2r.py
"""
import os
import json
import argparse


def load_enc_jsonl(path):
    """Load an encoded per-instruction jsonl into {instr_id: record}."""
    out = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            out[d['instr_id']] = d
    return out


def load_raw_instruction_text(path):
    """Map (path_id, instr_index) -> raw instruction text from R2R_<split>.json.

    Keyed by the same '<path_id>_<j>' convention the tours use, so we can attach
    human-readable text to each episode. Returns {} if the file is absent
    (e.g. prevalent aug, which has no raw-text file)."""
    if not os.path.exists(path):
        return {}
    data = json.load(open(path))
    text = {}
    for item in data:
        pid = str(item['path_id'])
        for j, instr in enumerate(item.get('instructions', [])):
            text['%s_%d' % (pid, j)] = instr
    return text


def build_split(split, tours_for_split, enc_dir, raw_dir):
    """Join one split's tours with encoded annotations + raw text."""
    enc_path = os.path.join(enc_dir, 'R2R_%s_enc.jsonl' % split)
    enc = load_enc_jsonl(enc_path)
    raw_text = load_raw_instruction_text(os.path.join(raw_dir, 'R2R_%s.json' % split))

    tours_out = []
    n_episodes = 0
    n_missing = 0
    scenes = set()
    tour_idx = 0
    # tours_for_split: {scan: [ [ep_id, ...], ... ]}
    for scan in sorted(tours_for_split.keys()):
        scenes.add(scan)
        for tour in tours_for_split[scan]:
            episodes = []
            for ep_id in tour:
                rec = enc.get(ep_id)
                if rec is None:
                    n_missing += 1
                    continue
                path_id = ep_id.rsplit('_', 1)[0]
                episodes.append({
                    'instr_id': ep_id,
                    'path_id': path_id,
                    'scan': rec['scan'],
                    'path': rec['path'],
                    'heading': rec['heading'],
                    'instr_encoding': rec['instr_encoding'],
                    'instruction': raw_text.get(ep_id, ''),
                })
                n_episodes += 1
            tours_out.append({
                'tour_id': '%s_t%d' % (split, tour_idx),
                'scan': scan,
                'episodes': episodes,
            })
            tour_idx += 1

    return {
        'split': split,
        'num_scenes': len(scenes),
        'num_tours': len(tours_out),
        'num_episodes': n_episodes,
        'num_missing': n_missing,
        'avg_episodes_per_tour': round(n_episodes / max(len(tours_out), 1), 2),
        'tours': tours_out,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets_dir', default='../datasets',
                    help='GR-DUET datasets/ root (default ../datasets from map_nav_src)')
    ap.add_argument('--splits', nargs='+', default=['train', 'val_seen', 'val_unseen'])
    args = ap.parse_args()

    ir2r_dir = os.path.join(args.datasets_dir, 'IR2R')
    enc_dir = os.path.join(args.datasets_dir, 'R2R', 'annotations', 'pretrain_map')
    raw_dir = os.path.join(args.datasets_dir, 'R2R', 'annotations')

    tours = json.load(open(os.path.join(ir2r_dir, 'tours_iVLN.json')))

    print('=' * 64)
    print('Materializing IR2R from tours_iVLN.json + R2R_<split>_enc.jsonl')
    print('=' * 64)
    summary = []
    for split in args.splits:
        if split not in tours:
            print('  [skip] split %s not in tours_iVLN.json (have %s)'
                  % (split, list(tours.keys())))
            continue
        result = build_split(split, tours[split], enc_dir, raw_dir)
        out_path = os.path.join(ir2r_dir, 'ir2r_%s.json' % split)
        with open(out_path, 'w') as f:
            json.dump(result, f)
        size_mb = os.path.getsize(out_path) / 1e6
        print('  %-12s scenes=%-4d tours=%-5d episodes=%-7d avg/tour=%-6s missing=%d  -> %s (%.1f MB)'
              % (split, result['num_scenes'], result['num_tours'],
                 result['num_episodes'], result['avg_episodes_per_tour'],
                 result['num_missing'], os.path.basename(out_path), size_mb))
        assert result['num_missing'] == 0, (
            'INCOMPLETE JOIN for %s: %d tour episodes have no encoded annotation'
            % (split, result['num_missing']))
        summary.append(result)

    print('-' * 64)
    print('All joins complete (0 missing). IR2R materialized at %s' % ir2r_dir)


if __name__ == '__main__':
    main()
