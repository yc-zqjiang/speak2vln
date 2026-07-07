import os
import sys
import json
import time
import numpy as np
from tqdm import tqdm
from collections import defaultdict

sys.path.append('.')
sys.path.append('..')

import torch
from tensorboardX import SummaryWriter

from utils.misc import set_random_seed
from utils.logger import write_to_record_file, print_progress, timeSince
from utils.distributed import init_distributed, is_default_gpu
from utils.distributed import all_gather, merge_dist_results

from utils.data import ImageFeaturesDB
from r2r.data_utils import construct_instrs, get_scans, load_official_r2r_split
from r2r.data_utils import load_ir2r_flat, load_ir2r_aug, load_ir2r_tours
from r2r.env import R2RNavBatch
from r2r.eval_utils import cal_dtw
from r2r.parser import parse_args

from r2r.agent import GMapNavAgent

import networkx as nx
from utils.data import load_nav_graphs

ERROR_MARGIN = 3.0

def build_dataset(args, rank=0, is_test=False):
    feat_db = ImageFeaturesDB(args.img_ft_file, args.image_feat_size)

    dataset_class = R2RNavBatch

    # because we don't use distributed sampler here
    # in order to make different processes deal with different training examples
    # we need to shuffle the data with different seed in each processes
    if args.aug is not None:
        aug_instr_data = construct_instrs(
            args.anno_dir, args.dataset, [args.aug], 
            tokenizer=args.tokenizer, max_instr_len=args.max_instr_len,
            is_test=is_test
        )
        aug_env = dataset_class(
            feat_db, aug_instr_data, args.connectivity_dir, 
            batch_size=args.batch_size, angle_feat_size=args.angle_feat_size, 
            seed=args.seed+rank, sel_data_idxs=None, name='aug', 
        )
    else:
        aug_env = None

    train_instr_data = construct_instrs(
        args.anno_dir, args.dataset, ['train'],
        tokenizer=args.tokenizer, max_instr_len=args.max_instr_len,
        is_test=is_test
    )
    # Exp-3 navigator-FT: override the train split with a per-user styled annotation json.
    if getattr(args, 'gsa_train_file', ''):
        train_instr_data = construct_instrs(
            args.anno_dir, args.dataset, [args.gsa_train_file],
            tokenizer=args.tokenizer, max_instr_len=args.max_instr_len, is_test=is_test)
        print(f'[ft] train split overridden -> {args.gsa_train_file}: {len(train_instr_data)} instrs', flush=True)
    train_env = dataset_class(
        feat_db, train_instr_data, args.connectivity_dir,
        batch_size=args.batch_size, 
        angle_feat_size=args.angle_feat_size, seed=args.seed+rank,
        sel_data_idxs=None, name='train', 
    )

    # Classic R2R official validation/test path. It bypasses the GSA/ESA scan
    # split machinery and evaluates one standard env per requested split.
    official_splits = [s for s in getattr(args, 'r2r_official_splits', '').split(',') if s.strip()]
    if official_splits:
        rewrites, rw_tok = None, None
        if getattr(args, 'gsa_rewrite_file', ''):
            with open(args.gsa_rewrite_file) as f:
                rewrites = json.load(f)
            from transformers import AutoTokenizer
            rw_tok = AutoTokenizer.from_pretrained('bert-base-uncased')
            print(f'[R2R official] loaded {len(rewrites)} rewrites from {args.gsa_rewrite_file}')
        val_envs = {}
        official_anno_dir = os.path.dirname(args.anno_dir)
        for split in official_splits:
            val_instr_data = load_official_r2r_split(
                official_anno_dir, split, max_instr_len=args.max_instr_len)
            if rewrites is not None:
                keep = []
                for it in val_instr_data:
                    if it['instr_id'] in rewrites:
                        it['instruction'] = rewrites[it['instr_id']]
                        it['instr_encoding'] = rw_tok.encode(
                            rewrites[it['instr_id']], add_special_tokens=True
                        )[:args.max_instr_len]
                        keep.append(it)
                val_instr_data = keep
            if getattr(args, 'r2r_max_episodes', 0) and args.r2r_max_episodes > 0:
                val_instr_data = val_instr_data[:args.r2r_max_episodes]
            val_envs[split] = dataset_class(
                feat_db, val_instr_data, args.connectivity_dir, batch_size=1,
                angle_feat_size=args.angle_feat_size, seed=args.seed+rank,
                sel_data_idxs=None if args.world_size < 2 else (rank, args.world_size), name=split,
            )
        return train_env, val_envs, aug_env, {s: [] for s in official_splits}

    # contribution-3 Gate-0: override the hardcoded val list when --gsa_val_splits set.
    if getattr(args, 'gsa_val_splits', ''):
        val_env_names = [s for s in args.gsa_val_splits.split(',') if s.strip()]
    else:
        # val_env_names = ['Validation_Residential_Basic', 'Validation_Non-residential_Basic', 'Validation_Non-residential_Scene']
        val_env_names = ['Test_Residential_Basic', 'Test_Non-residential_Basic', 'Test_Non-residential_Scene']

    env2scans = get_scans(args.anno_dir, val_env_names)
    val_env_names = []
    for env_name, scans in env2scans.items():
        for scan in scans:
            val_env_names.append(f"{env_name}:{scan}")

    sub_n = getattr(args, 'gsa_subsample_per_scan', 0)
    # Gate-1: load canonical rewrites + a bert tokenizer once; eval is restricted
    # to the rewritten instr_ids and their encodings are recomputed from the rewrite.
    rewrites, rw_tok = None, None
    if getattr(args, 'gsa_rewrite_file', ''):
        with open(args.gsa_rewrite_file) as f:
            rewrites = json.load(f)
        from transformers import AutoTokenizer
        rw_tok = AutoTokenizer.from_pretrained('bert-base-uncased')
        print(f'[Gate-1] loaded {len(rewrites)} rewrites; restricting eval to them')

    val_envs = {}
    for split in val_env_names:
        val_instr_data = construct_instrs(
            args.anno_dir, args.dataset, [split],
            tokenizer=args.tokenizer, max_instr_len=args.max_instr_len,
            is_test=is_test
        )
        if rewrites is not None:
            keep = []
            for it in val_instr_data:
                if it['instr_id'] in rewrites:
                    it['instruction'] = rewrites[it['instr_id']]
                    it['instr_encoding'] = rw_tok.encode(
                        rewrites[it['instr_id']], add_special_tokens=True
                    )[:args.max_instr_len]
                    keep.append(it)
            val_instr_data = keep
            if len(val_instr_data) == 0:
                continue   # this scan has no rewritten ids; skip empty env
        if sub_n and sub_n > 0:
            # keep the first N unique path_ids (file order is path-aligned across
            # users), so the subsample is identical across all 5 user splits.
            keep, seen = [], []
            for it in val_instr_data:
                pid = it['instr_id'].rsplit('_', 1)[0]
                if pid not in seen:
                    if len(seen) >= sub_n:
                        continue
                    seen.append(pid)
                keep.append(it)
            val_instr_data = keep
        val_env = dataset_class(
            feat_db, val_instr_data, args.connectivity_dir, batch_size=1,
            angle_feat_size=args.angle_feat_size, seed=args.seed+rank,
            sel_data_idxs=None if args.world_size < 2 else (rank, args.world_size), name=split,
        )   # evaluation using all objects
        val_envs[split] = val_env

    return train_env, val_envs, aug_env, env2scans

def train(args, train_env, val_envs, aug_env=None, rank=-1, env2scans=None):
    default_gpu = is_default_gpu(args)

    if default_gpu:
        with open(os.path.join(args.log_dir, 'training_args.json'), 'w') as outf:
            json.dump(vars(args), outf, indent=4)
        writer = SummaryWriter(log_dir=args.log_dir)
        record_file = os.path.join(args.log_dir, 'train.txt')
        write_to_record_file(str(args) + '\n\n', record_file)

    agent_class = GMapNavAgent
    listner = agent_class(args, train_env, rank=rank)

    # resume file
    start_iter = 0
    if args.resume_file is not None:
        start_iter = listner.load(os.path.join(args.resume_file))
        if default_gpu:
            write_to_record_file(
                "\nLOAD the model from {}, iteration ".format(args.resume_file, start_iter),
                record_file
            )

    # first evaluation
    if args.eval_first:
        srs = defaultdict(list)
        loss_str = "validation before training"
        for env_name, env in tqdm(val_envs.items()):
            listner.env = env
            # Get validation distance from goal under test evaluation conditions
            listner.test(use_dropout=False, feedback='argmax', iters=None)
            preds = listner.get_results()
            # gather distributed results
            preds = merge_dist_results(all_gather(preds))
            if default_gpu:
                score_summary, _ = env.eval_metrics(preds)
                srs[env_name.split(":")[0]].append(score_summary['sr'])
        if default_gpu:
            for k, v in srs.items():
                mean_sr = np.mean(v)
                loss_str += ", %s " % k
                loss_str += ', %s: %.2f' % ('sr', mean_sr)
            write_to_record_file(loss_str, record_file)

    start = time.time()
    if default_gpu:
        write_to_record_file(
            '\nListener training starts, start iteration: %s' % str(start_iter), record_file
        )

    best_val = {k.split(":")[0]: {"spl": 0., "sr": 0., "state":""} for k in env2scans.keys()}
    for idx in range(start_iter, start_iter+args.iters, args.log_every):
        listner.logs = defaultdict(list)
        interval = min(args.log_every, start_iter+args.iters-idx)
        iter = idx + interval

        # Train for log_every interval
        if aug_env is None:
            listner.env = train_env
            listner.train(interval, feedback=args.feedback)  # Train interval iters
        else:
            jdx_length = len(range(interval // 2))
            for jdx in range(interval // 2):
                # Train with GT data
                listner.env = train_env
                listner.train(1, feedback=args.feedback)

                # Train with Augmented data
                listner.env = aug_env
                listner.train(1, feedback=args.feedback)

                if default_gpu:
                    print_progress(jdx, jdx_length, prefix='Progress:', suffix='Complete', bar_length=50)

        if default_gpu:
            # Log the training stats to tensorboard
            total = max(sum(listner.logs['total']), 1)          # RL: total valid actions for all examples in the batch
            length = max(len(listner.logs['critic_loss']), 1)   # RL: total (max length) in the batch
            critic_loss = sum(listner.logs['critic_loss']) / total
            policy_loss = sum(listner.logs['policy_loss']) / total
            RL_loss = sum(listner.logs['RL_loss']) / max(len(listner.logs['RL_loss']), 1)
            IL_loss = sum(listner.logs['IL_loss']) / max(len(listner.logs['IL_loss']), 1)
            entropy = sum(listner.logs['entropy']) / total
            writer.add_scalar("loss/critic", critic_loss, idx)
            writer.add_scalar("policy_entropy", entropy, idx)
            writer.add_scalar("loss/RL_loss", RL_loss, idx)
            writer.add_scalar("loss/IL_loss", IL_loss, idx)
            writer.add_scalar("total_actions", total, idx)
            writer.add_scalar("max_length", length, idx)
            write_to_record_file(
                "\ntotal_actions %d, max_length %d, entropy %.4f, IL_loss %.4f, RL_loss %.4f, policy_loss %.4f, critic_loss %.4f" % (
                    total, length, entropy, IL_loss, RL_loss, policy_loss, critic_loss),
                record_file
            )

        # Run validation
        loss_str = "iter {}".format(iter)
        srs = defaultdict(list)		
        for env_name, env in val_envs.items():
            listner.env = env

            # Get validation distance from goal under test evaluation conditions
            listner.test(use_dropout=False, feedback='argmax', iters=None)
            preds = listner.get_results()
            preds = merge_dist_results(all_gather(preds))

            if default_gpu:
                score_summary, _ = env.eval_metrics(preds)
                srs[env_name.split(":")[0]].append(score_summary['sr'])

        for k, v in srs.items():
            mean_sr = np.mean(v)
            loss_str += ", %s " % k
            loss_str += ', %s: %.2f' % ('sr', mean_sr)
            writer.add_scalar('%s/%s' % ('sr', k), mean_sr, idx)
            # select model by spl
            if k in best_val:
                if mean_sr >= best_val[k]['sr']:
                    has_aug = True if aug_env is not None else False
                    init_way = 'memory' if 'full_graph' in args.bert_ckpt_file else 'original'
                    best_val[k]['spl'] = score_summary['spl']
                    best_val[k]['sr'] = score_summary['sr']
                    best_val[k]['state'] = 'Iter %d %s' % (iter, loss_str)
                    listner.save(idx, os.path.join(args.ckpt_dir, f"best_{k}_memory_train_{args.max_traj_num}_{has_aug}_{init_way}"))

        if default_gpu:
            write_to_record_file(
                ('%s (%d %d%%) %s' % (timeSince(start, float(iter)/args.iters), iter, float(iter)/args.iters*100, loss_str)),
                record_file
            )

def valid(args, train_env, val_envs, rank=-1):
    default_gpu = is_default_gpu(args)

    agent_class = GMapNavAgent
    agent = agent_class(args, train_env, rank=rank)

    if args.resume_file is not None:
        print("Loaded the listener model at iter %d from %s" % (
            agent.load(args.resume_file), args.resume_file))

    if default_gpu:
        with open(os.path.join(args.log_dir, 'validation_args.json'), 'w') as outf:
            json.dump(vars(args), outf, indent=4)
        record_file = os.path.join(args.log_dir, 'valid.txt')
        write_to_record_file(str(args) + '\n\n', record_file)

    srs = defaultdict(list)
    spls = defaultdict(list)
    tls = defaultdict(list)
    nes = defaultdict(list)
    ndtws = defaultdict(list)
    per_episode = defaultdict(dict)   # contribution-3 Gate-0: {env_base: {instr_id: success}}
    for env_name, env in val_envs.items():
        agent.logs = defaultdict(list)
        agent.env = env

        iters = None
        start_time = time.time()
        agent.test(
            use_dropout=False, feedback='argmax', iters=iters)
        print(env_name, 'cost time: %.2fs' % (time.time() - start_time))
        preds = agent.get_results(detailed_output=args.detailed_output)
        preds = merge_dist_results(all_gather(preds))

        if default_gpu:
            score_summary, ep_metrics = env.eval_metrics(preds)
            env_base = env_name.split(":")[0]
            srs[env_base].append(score_summary['sr'])
            spls[env_base].append(score_summary['spl'])
            tls[env_base].append(score_summary['lengths'])
            nes[env_base].append(score_summary['nav_error'])
            ndtws[env_base].append(score_summary['nDTW'])
            # Gate-0: stash per-episode success keyed by instr_id for paired analysis
            for iid, suc in zip(ep_metrics['instr_id'], ep_metrics['success']):
                per_episode[env_base][iid] = int(suc)
            
    results = {}
    for k, v in srs.items():
        mean_sr = np.mean(v)
        mean_spl = np.mean(spls[k])
        mean_tl = np.mean(tls[k])
        mean_ne = np.mean(nes[k])
        mean_ndtw = np.mean(ndtws[k])
        results[k] = {"sr": mean_sr, "spl": mean_spl,  "tl": mean_tl,  "ne": mean_ne,  "ndtw": mean_ndtw}
    
    with open(os.path.join(args.log_dir, f'best_valid_{args.resume_file.split("/")[-1]}.json'), 'w') as f:
        json.dump(results, f, indent=4)

    # contribution-3 Gate-0: dump per-episode success flags per env for paired
    # cross-user SR-spread / McNemar analysis.
    if default_gpu and getattr(args, 'per_episode_dir', ''):
        os.makedirs(args.per_episode_dir, exist_ok=True)
        for env_base, id2suc in per_episode.items():
            out = os.path.join(args.per_episode_dir, f'{env_base}.json')
            with open(out, 'w') as f:
                json.dump({'env': env_base,
                           'metrics': results.get(env_base, {}),
                           'sr_micro': 100.0 * sum(id2suc.values()) / max(1, len(id2suc)),
                           'n': len(id2suc),
                           'success': id2suc}, f, indent=2)
            print(f'[Gate-0] wrote {len(id2suc)} per-episode flags -> {out}')
        # CERTIN (env-gated): dump per-episode frozen-policy action-entropy (behavioral score b(x)).
        if os.environ.get('CERTIN_ENTROPY_DUMP'):
            _ent = getattr(agent, '_ep_entropy', {})
            with open(os.path.join(args.per_episode_dir, 'entropy.json'), 'w') as f:
                json.dump(_ent, f)
            print(f'[CERTIN] wrote {len(_ent)} per-episode entropies -> {args.per_episode_dir}/entropy.json')

###############################################################################
# IR2R (Iterative R2R) -- separate code path; does not touch the GSA-R2R funcs.
#
# Memory model: GR-DUET's persistent self.gmaps resets once per `agent.test()`
# call (= once per env). So we build ONE env per tour (batch_size=1, no shuffle)
# => memory accumulates over the tour's episode sequence and resets at the tour
# boundary, which is exactly IR2R semantics. Tours are sharded across GPUs (a
# whole tour stays on one rank to keep its memory intact); per-episode results
# are all_gathered and metrics are computed on rank 0.
###############################################################################

def build_graph_cache(connectivity_dir, scans):
    """Precompute graphs + all-pairs shortest paths/distances once for a set of
    scans, so many per-tour envs of the same scan can share them."""
    graphs = load_nav_graphs(connectivity_dir, scans)
    shortest_paths, shortest_distances = {}, {}
    for scan, G in graphs.items():
        shortest_paths[scan] = dict(nx.all_pairs_dijkstra_path(G))
        shortest_distances[scan] = dict(nx.all_pairs_dijkstra_path_length(G))
    return {'graphs': graphs, 'shortest_paths': shortest_paths,
            'shortest_distances': shortest_distances}


def _eval_one(shortest_distances, pred_path, gt_path):
    """Single-episode metrics, mirroring R2RNavBatch._eval_item exactly."""
    path = sum(pred_path, [])
    nav_error = shortest_distances[path[-1]][gt_path[-1]]
    tl = float(np.sum([shortest_distances[a][b] for a, b in zip(path[:-1], path[1:])]))
    gt_len = float(np.sum([shortest_distances[a][b] for a, b in zip(gt_path[:-1], gt_path[1:])]))
    success = float(nav_error < ERROR_MARGIN)
    spl = success * gt_len / max(tl, gt_len, 0.01)
    dtw = cal_dtw(shortest_distances, path, gt_path, success, ERROR_MARGIN)
    return {'success': success, 'spl': spl, 'nav_error': nav_error,
            'trajectory_lengths': tl, 'gt_length': gt_len,
            'nDTW': dtw['nDTW'], 'DTW': dtw['DTW']}


def _tour_ndtw(pairs, sd):
    """Faithful port of IVLN's window-constrained tour nDTW (eval_utils.py).

    Concatenate per-episode (agent_nodes, gt_nodes), tagging each node with its
    episode id; build the DTW window that forbids every episode-boundary GT
    column except the single pinned (agent_row) cell; run symmetric1 DTW; then
    nDTW = exp(-distance / (total_gt_nodes * threshold)).

    When the pinned staircase makes the window infeasible (a tour with large
    per-episode |agent_len - gt_len| mismatch -- dtw-python would return inf
    there too), fall back to the sum of independent per-episode DTW distances
    with the same normalization. Returns (ndtw, used_fallback)."""
    ap, gp = [], []
    for e, (an, gn) in enumerate(pairs):
        ap += [(x, e) for x in an]
        gp += [(x, e) for x in gn]
    n, m = len(ap), len(gp)
    pin_col = {}
    aidx, gidx = [], []
    for i in range(1, n):
        if ap[i][1] != ap[i - 1][1]:
            aidx += [i - 1, i]
    for j in range(1, m):
        if gp[j][1] != gp[j - 1][1]:
            gidx += [j - 1, j]
    for ai, gj in zip(aidx, gidx):
        pin_col[gj] = ai
    D = np.full((n + 1, m + 1), np.inf)
    D[0][0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if (j - 1) in pin_col and pin_col[j - 1] != (i - 1):
                continue
            D[i][j] = sd[ap[i - 1][0]][gp[j - 1][0]] + min(D[i - 1][j], D[i][j - 1], D[i - 1][j - 1])
    dist = D[n][m]
    fallback = not np.isfinite(dist)
    if fallback:
        dist = sum(cal_dtw(sd, an, gn)['DTW'] for an, gn in pairs)
    return float(np.exp(-dist / (m * ERROR_MARGIN))), fallback


def compute_ir2r_metrics(tours, preds_by_id, shortest_distances):
    """Per-episode metrics (averaged over all episodes) + tour metrics
    (t-sr / t-spl / t-nDTW), following the official IVLN aggregation."""
    ep_succ, ep_spl, ep_ne, ep_tl, ep_ndtw = [], [], [], [], []
    total_len = sum(len(t['episodes']) for t in tours)
    t_sr = t_spl = t_ndtw = 0.0
    n_missing = 0
    n_ndtw_fallback = 0
    per_ep = {}   # contribution-3 IR2R-User: {instr_id: success} for paired arm stats
    for tour in tours:
        eps = tour['episodes']
        if len(eps) == 0:
            continue
        weight = len(eps) / total_len
        inner_w, inner_sr, inner_spl = [], [], []
        tour_pairs = []
        for ep in eps:
            iid = ep['instr_id']
            if iid not in preds_by_id:
                n_missing += 1
                continue
            sd = shortest_distances[ep['scan']]
            flat = sum(preds_by_id[iid], [])
            s = _eval_one(sd, preds_by_id[iid], ep['path'])
            ep_succ.append(s['success']); ep_spl.append(s['spl'])
            per_ep[iid] = int(s['success'])
            ep_ne.append(s['nav_error']); ep_tl.append(s['trajectory_lengths'])
            ep_ndtw.append(s['nDTW'])
            inner_w.append(max(s['gt_length'], s['trajectory_lengths']) / max(s['gt_length'], 1e-6))
            inner_sr.append(s['success']); inner_spl.append(s['spl'])
            tour_pairs.append((flat, ep['path']))
        if inner_w:
            iw = np.array(inner_w) / sum(inner_w)
            t_sr += weight * float((iw * np.array(inner_sr)).sum())
            t_spl += weight * float((iw * np.array(inner_spl)).sum())
            sd = shortest_distances[eps[0]['scan']]
            tn, fb = _tour_ndtw(tour_pairs, sd)
            t_ndtw += weight * tn
            n_ndtw_fallback += int(fb)
    mean = lambda x: float(np.mean(x)) if len(x) else 0.0
    return {
        'sr': mean(ep_succ) * 100, 'spl': mean(ep_spl) * 100,
        'ne': mean(ep_ne), 'tl': mean(ep_tl), 'ndtw': mean(ep_ndtw) * 100,
        't_sr': t_sr * 100, 't_spl': t_spl * 100, 't_ndtw': t_ndtw * 100,
        'n_episodes': len(ep_succ), 'n_missing': n_missing,
        'n_ndtw_fallback': n_ndtw_fallback,
        'per_ep_success': per_ep,
    }


def build_dataset_ir2r(args, rank=0, is_test=False):
    feat_db = ImageFeaturesDB(args.img_ft_file, args.image_feat_size)

    # ----- training env (GR-DUET environment-specific training; per-scan memory,
    #       so tour order does not matter for training) -----
    train_env, aug_env = None, None
    if not args.test:
        train_data = load_ir2r_flat(args.ir2r_dir, 'train', max_instr_len=args.max_instr_len)
        train_env = R2RNavBatch(
            feat_db, train_data, args.connectivity_dir,
            batch_size=args.batch_size, angle_feat_size=args.angle_feat_size,
            seed=args.seed + rank, name='train',
        )
        if args.aug is not None:
            aug_data = load_ir2r_aug(args.aug, max_instr_len=args.max_instr_len)
            aug_env = R2RNavBatch(
                feat_db, aug_data, args.connectivity_dir,
                batch_size=args.batch_size, angle_feat_size=args.angle_feat_size,
                seed=args.seed + rank, name='aug',
            )

    # ----- per-tour eval envs (one env per tour; tours sharded across ranks) -----
    if getattr(args, 'ir2r_custom_splits', ''):
        eval_splits = [s for s in args.ir2r_custom_splits.split(',') if s.strip()]
    else:
        eval_splits = ['val_seen', 'val_unseen'] if args.test else args.ir2r_eval_splits
    val_tour_envs = {}     # split -> list of (tour_meta, env) for THIS rank
    graph_caches = {}      # split -> full graph cache (all scans) for metrics
    for split in eval_splits:
        tours = load_ir2r_tours(args.ir2r_dir, split, max_instr_len=args.max_instr_len)
        if args.ir2r_max_tours > 0:
            tours = tours[:args.ir2r_max_tours]
        scans = set(t['scan'] for t in tours)
        gcache = build_graph_cache(args.connectivity_dir, scans)
        graph_caches[split] = {'cache': gcache, 'tours': tours}
        cand_buffer = {}   # shared make_candidate cache across this split's tours
        my_envs = []
        for i, tour in enumerate(tours):
            if args.world_size > 1 and (i % args.world_size != rank):
                continue
            env = R2RNavBatch(
                feat_db, list(tour['episodes']), args.connectivity_dir,
                batch_size=1, angle_feat_size=args.angle_feat_size,
                seed=args.seed, name='%s:%s' % (tour['tour_id'], tour['scan']),
                shuffle=False, graph_cache=gcache, cand_buffer=cand_buffer,
            )
            my_envs.append((tour, env))
        val_tour_envs[split] = my_envs

    return train_env, val_tour_envs, aug_env, graph_caches


def eval_ir2r_split(agent, split, val_tour_envs, graph_caches, default_gpu):
    """Run this rank's tour shard for one split, gather, compute metrics on rank0.

    Each rank evaluates a DIFFERENT set of tours, so we must avoid any DDP
    collective inside the eval forward (otherwise ranks with different tour
    counts desync before reaching the all_gather). We temporarily unwrap the DDP
    module and run under no_grad; the wrapper is restored for continued training.
    """
    wrapped = agent.vln_bert
    agent.vln_bert = wrapped.module if hasattr(wrapped, 'module') else wrapped
    rank_preds = []
    try:
        with torch.no_grad():
            for tour, env in val_tour_envs[split]:
                agent.env = env
                agent.test(use_dropout=False, feedback='argmax', iters=None)
                rank_preds.extend(agent.get_results())
    finally:
        agent.vln_bert = wrapped
    # gather per-episode predictions from all ranks
    all_preds = merge_dist_results(all_gather(rank_preds))
    if not default_gpu:
        return None
    preds_by_id = {p['instr_id']: p['trajectory'] for p in all_preds}
    tours = graph_caches[split]['tours']
    sd = graph_caches[split]['cache']['shortest_distances']
    return compute_ir2r_metrics(tours, preds_by_id, sd)


def train_ir2r(args, train_env, val_tour_envs, aug_env=None, rank=-1, graph_caches=None):
    default_gpu = is_default_gpu(args)
    if default_gpu:
        with open(os.path.join(args.log_dir, 'training_args.json'), 'w') as outf:
            json.dump(vars(args), outf, indent=4)
        writer = SummaryWriter(log_dir=args.log_dir)
        record_file = os.path.join(args.log_dir, 'train.txt')
        write_to_record_file(str(args) + '\n\n', record_file)

    listner = GMapNavAgent(args, train_env, rank=rank)

    start_iter = 0
    if args.resume_file is not None:
        start_iter = listner.load(os.path.join(args.resume_file))
        if default_gpu:
            write_to_record_file('\nLOAD the model from {}, iteration {}'.format(
                args.resume_file, start_iter), record_file)

    def run_validation(tag, iter_idx):
        loss_str = tag
        sel = 0.0
        for split in val_tour_envs:
            res = eval_ir2r_split(listner, split, val_tour_envs, graph_caches, default_gpu)
            if default_gpu and res is not None:
                loss_str += "\n  %s: SR %.2f SPL %.2f nDTW %.2f NE %.2f TL %.2f | t-SR %.2f t-SPL %.2f t-nDTW %.2f (n=%d)" % (
                    split, res['sr'], res['spl'], res['ndtw'], res['ne'], res['tl'],
                    res['t_sr'], res['t_spl'], res['t_ndtw'], res['n_episodes'])
                for m in ['sr', 'spl', 'ndtw', 't_sr', 't_spl', 't_ndtw']:
                    writer.add_scalar('%s/%s' % (split, m), res[m], iter_idx)
                if split == args.ir2r_eval_splits[-1]:
                    sel = res['sr'] + res['spl']
        if default_gpu:
            write_to_record_file(loss_str, record_file)
        return sel

    if args.eval_first:
        run_validation('validation before training', start_iter)

    start = time.time()
    best_sel = -1.0
    for idx in range(start_iter, start_iter + args.iters, args.log_every):
        listner.logs = defaultdict(list)
        interval = min(args.log_every, start_iter + args.iters - idx)
        iter = idx + interval

        if aug_env is None:
            listner.env = train_env
            listner.train(interval, feedback=args.feedback)
        else:
            for jdx in range(interval // 2):
                listner.env = train_env
                listner.train(1, feedback=args.feedback)
                listner.env = aug_env
                listner.train(1, feedback=args.feedback)
                if default_gpu:
                    print_progress(jdx, interval // 2, prefix='Progress:', suffix='Complete', bar_length=50)

        if default_gpu:
            IL_loss = sum(listner.logs['IL_loss']) / max(len(listner.logs['IL_loss']), 1)
            write_to_record_file("\niter %d, IL_loss %.4f" % (iter, IL_loss), record_file)

        # periodic validation
        if (idx // args.log_every) % args.val_every == 0 or iter >= start_iter + args.iters:
            sel = run_validation("iter %d (%s)" % (iter, timeSince(start, float(iter) / args.iters)), idx)
            if default_gpu and sel >= best_sel:
                best_sel = sel
                listner.save(idx, os.path.join(args.ckpt_dir, "best_ir2r"))
                write_to_record_file("  -> saved best_ir2r (sel=%.2f)" % sel, record_file)


def valid_ir2r(args, val_tour_envs, graph_caches, rank=-1):
    default_gpu = is_default_gpu(args)
    agent = GMapNavAgent(args, None, rank=rank)
    if args.resume_file is not None:
        print("Loaded the listener model at iter %d from %s" % (
            agent.load(args.resume_file), args.resume_file))
    if default_gpu:
        record_file = os.path.join(args.log_dir, 'valid.txt')
        write_to_record_file(str(args) + '\n\n', record_file)

    results = {}
    for split in val_tour_envs:
        start_time = time.time()
        res = eval_ir2r_split(agent, split, val_tour_envs, graph_caches, default_gpu)
        if default_gpu and res is not None:
            results[split] = res
            write_to_record_file(
                "%s (%.1fs): SR %.2f SPL %.2f nDTW %.2f NE %.2f TL %.2f | "
                "t-SR %.2f t-SPL %.2f t-nDTW %.2f (n=%d, missing=%d)" % (
                    split, time.time() - start_time, res['sr'], res['spl'], res['ndtw'],
                    res['ne'], res['tl'], res['t_sr'], res['t_spl'], res['t_ndtw'],
                    res['n_episodes'], res['n_missing']), record_file)
    if default_gpu:
        out = os.path.join(args.log_dir, 'ir2r_results_%s.json' % (
            os.path.basename(args.resume_file) if args.resume_file else 'model'))
        with open(out, 'w') as f:
            json.dump(results, f, indent=4)
        print('IR2R results written to %s' % out)
        # Optional behavioral confidence dump for selector-style experiments.
        # GMapNavAgent.rollout_test accumulates per-instruction action entropy
        # across all tour rollouts when CERTIN_ENTROPY_DUMP is set.
        if os.environ.get('CERTIN_ENTROPY_DUMP'):
            ent = getattr(agent, '_ep_entropy', {})
            ent_out = os.path.join(args.log_dir, 'ir2r_entropy_%s.json' % (
                os.path.basename(args.resume_file) if args.resume_file else 'model'))
            with open(ent_out, 'w') as f:
                json.dump(ent, f)
            print('IR2R entropy written to %s (%d episodes)' % (ent_out, len(ent)))


def main():
    args = parse_args()

    if args.world_size > 1:
        # torchrun sets LOCAL_RANK per process; needed for set_device + DDP device_ids
        args.local_rank = int(os.environ.get('LOCAL_RANK', args.local_rank))
        rank = init_distributed(args)
        torch.cuda.set_device(args.local_rank)
    else:
        rank = 0

    set_random_seed(args.seed + rank)

    if args.ir2r:
        train_env, val_tour_envs, aug_env, graph_caches = build_dataset_ir2r(
            args, rank=rank, is_test=args.test)
        if not args.test:
            train_ir2r(args, train_env, val_tour_envs, aug_env=aug_env,
                       rank=rank, graph_caches=graph_caches)
        else:
            valid_ir2r(args, val_tour_envs, graph_caches, rank=rank)
        return

    train_env, val_envs, aug_env, env2scans = build_dataset(args, rank=rank, is_test=args.test)

    if not args.test:
        train(args, train_env, val_envs, aug_env=aug_env, rank=rank, env2scans=env2scans)
    else:
        valid(args, train_env, val_envs, rank=rank)
            

if __name__ == '__main__':
    main()
