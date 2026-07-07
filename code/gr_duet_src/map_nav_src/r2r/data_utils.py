import os
import json
import numpy as np

def load_instr_datasets(anno_dir, dataset, splits, tokenizer, is_test=True):
    data = []
    for split in splits:
        if "/" not in split:
            if split == "train":    # the official splits
                filepath = os.path.join(anno_dir, 'Train', '%s_%s_enc.json' % (dataset.upper(), split))

                with open(filepath) as f:
                    new_data = json.load(f)
            else:
                env_name = split.split(':')[0]
                prefix1 = env_name.split('_')[0]
                prefix2 = env_name.split('_')[1]
                prefix3 = env_name.split('_')[2]
                scan = split.split(':')[1]
                if prefix3 == 'User':
                    character = env_name.split('_')[3]
                    filepath = os.path.join(anno_dir, prefix1, prefix2, prefix3, f"{character}.json")   
                else:
                    filepath = os.path.join(anno_dir, prefix1, prefix2, prefix3)
                    file_name = os.listdir(filepath)[0]
                    filepath = os.path.join(filepath, file_name)
                with open(filepath) as f:
                    new_data = json.load(f)
                new_data = [item for item in new_data if item['scan'] == scan]
        else:   # augmented data
            print('\nLoading augmented data %s for pretraining...' % os.path.basename(split))
            with open(split) as f:
                new_data = json.load(f)    
        # Join
        data += new_data
    return data

def construct_instrs(anno_dir, dataset, splits, tokenizer, max_instr_len=512, is_test=True):
    data = []
    for i, item in enumerate(load_instr_datasets(anno_dir, dataset, splits, tokenizer, is_test=is_test)):
        # Split multiple instructions into separate entries
        for j, instr in enumerate(item['instructions']):
            new_item = dict(item)
            new_item['instr_id'] = '%s_%d' % (item['path_id'], j)
            new_item['instruction'] = instr
            new_item['instr_encoding'] = item['instr_encodings'][j][:max_instr_len]
            del new_item['instructions']
            del new_item['instr_encodings']
            data.append(new_item)
    return data

def load_official_r2r_split(anno_dir, split, max_instr_len=512):
    """Load classic R2R train/val_seen/val_unseen split as one item per instruction.

    The raw R2R json carries human text but no BERT encodings in this checkout.
    The paired pretrain_map jsonl carries instr_id-aligned encodings but omits
    text, so we join both sources by `<path_id>_<instruction_index>`.
    """
    raw_path = os.path.join(anno_dir, 'R2R_%s.json' % split)
    enc_path = os.path.join(anno_dir, 'pretrain_map', 'R2R_%s_enc.jsonl' % split)
    raw_text = {}
    raw_meta = {}
    with open(raw_path) as f:
        for item in json.load(f):
            pid = str(item['path_id'])
            raw_meta[pid] = item
            for j, instr in enumerate(item.get('instructions', [])):
                raw_text['%s_%d' % (pid, j)] = instr
    data = []
    with open(enc_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            iid = rec['instr_id']
            pid = iid.rsplit('_', 1)[0]
            item = raw_meta.get(pid, {})
            out = dict(rec)
            out['path_id'] = pid
            out['instruction'] = raw_text.get(iid, '')
            out['instr_encoding'] = rec['instr_encoding'][:max_instr_len]
            out.setdefault('scan', item.get('scan'))
            out.setdefault('path', item.get('path'))
            out.setdefault('heading', item.get('heading', 0.0))
            data.append(out)
    return data

###############################################################################
# IR2R (Iterative R2R) loaders
#
# IR2R episodes come pre-encoded (one record per instruction) so we do NOT run
# the GSA-R2R `construct_instrs` explode step. The materialized files produced by
# scripts/build_ir2r.py already carry every key the env/_get_obs needs:
#   instr_id, path_id, scan, path, heading, instr_encoding, instruction
###############################################################################

def _finalize_ir2r_item(item, max_instr_len):
    item = dict(item)
    item['instr_encoding'] = item['instr_encoding'][:max_instr_len]
    if 'path_id' not in item or item['path_id'] is None:
        item['path_id'] = item['instr_id'].rsplit('_', 1)[0]
    item.setdefault('instruction', '')
    return item


def load_ir2r_tours(ir2r_dir, split, max_instr_len=200):
    """Load a materialized IR2R split as a list of tours.

    Returns: list of dicts {tour_id, scan, episodes:[item,...]} with episodes in
    the canonical tour order (do NOT shuffle within a tour)."""
    path = os.path.join(ir2r_dir, 'ir2r_%s.json' % split)
    blob = json.load(open(path))
    tours = []
    for tour in blob['tours']:
        episodes = [_finalize_ir2r_item(ep, max_instr_len) for ep in tour['episodes']]
        if len(episodes) == 0:
            continue
        tours.append({'tour_id': tour['tour_id'], 'scan': tour['scan'], 'episodes': episodes})
    return tours


def load_ir2r_flat(ir2r_dir, split, max_instr_len=200):
    """Load a materialized IR2R split flattened to a single instruction list
    (used for GR-DUET environment-specific *training*, which accumulates memory
    per scan rather than per tour, so tour order does not matter)."""
    data = []
    for tour in load_ir2r_tours(ir2r_dir, split, max_instr_len):
        data.extend(tour['episodes'])
    return data


def load_ir2r_aug(enc_jsonl_path, max_instr_len=200):
    """Load a per-instruction encoded jsonl (e.g. prevalent aug) as a flat list."""
    data = []
    with open(enc_jsonl_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            data.append(_finalize_ir2r_item(d, max_instr_len))
    return data


def get_scans(anno_dir, splits):
    env2scan = {}
    for split in splits:
        prefix1 = split.split('_')[0]
        prefix2 = split.split('_')[1]
        prefix3 = split.split('_')[2]
        if prefix3 == 'User':
            character = split.split('_')[3]
            filepath = os.path.join(anno_dir, prefix1, prefix2, prefix3, f"{character}.json")   
        else:
            filepath = os.path.join(anno_dir, prefix1, prefix2, prefix3)
            file_name = os.listdir(filepath)[0]
            filepath = os.path.join(filepath, file_name)
        with open(filepath) as f:
            data = json.load(f)
        scans = list(set([item['scan'] for item in data]))
        env2scan[split] = scans
    return env2scan
