import argparse
import os


def parse_args():
    parser = argparse.ArgumentParser(description="")

    parser.add_argument('--root_dir', type=str, default='../datasets')
    parser.add_argument('--dataset', type=str, default='r2r', choices=['r2r', 'r4r'])
    parser.add_argument('--output_dir', type=str, default='default', help='experiment id')
    parser.add_argument('--seed', type=int, default=0)

    parser.add_argument('--tokenizer', choices=['bert', 'xlm'], default='bert')

    parser.add_argument('--act_visited_nodes', action='store_true', default=False)
    parser.add_argument('--fusion', choices=['global', 'local', 'avg', 'dynamic'])
    parser.add_argument('--expl_sample', action='store_true', default=False)
    parser.add_argument('--expl_max_ratio', type=float, default=0.6)
    parser.add_argument('--expert_policy', default='spl', choices=['spl', 'ndtw'])

    # distributional training (single-node, multiple-gpus)
    parser.add_argument('--world_size', type=int, default=1, help='number of gpus')
    parser.add_argument('--local_rank', type=int, default=-1)
    parser.add_argument("--node_rank", type=int, default=0, help="Id of the node")
    
    # General
    parser.add_argument('--iters', type=int, default=100000, help='training iterations')
    parser.add_argument('--log_every', type=int, default=1000)
    parser.add_argument('--eval_first', action='store_true', default=False)

    # Data preparation
    parser.add_argument('--max_instr_len', type=int, default=80)
    parser.add_argument('--max_action_len', type=int, default=15)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--ignoreid', type=int, default=-100, help='ignoreid for action')
    
    # Load the model from
    parser.add_argument("--resume_file", default=None, help='path of the trained model')
    parser.add_argument("--resume_optimizer", action="store_true", default=False)

    # Augmented Paths from
    parser.add_argument("--aug", default=None)
    parser.add_argument('--bert_ckpt_file', default=None, help='init vlnbert')

    # Listener Model Config
    parser.add_argument("--ml_weight", type=float, default=0.20)
    parser.add_argument('--entropy_loss_weight', type=float, default=0.01)

    parser.add_argument("--features", type=str, default='vitbase')

    parser.add_argument('--fix_lang_embedding', action='store_true', default=False)
    parser.add_argument('--fix_pano_embedding', action='store_true', default=False)
    parser.add_argument('--fix_local_branch', action='store_true', default=False)

    parser.add_argument('--num_l_layers', type=int, default=9)
    parser.add_argument('--num_pano_layers', type=int, default=2)
    parser.add_argument('--num_x_layers', type=int, default=4)

    parser.add_argument('--enc_full_graph', default=False, action='store_true')
    parser.add_argument('--graph_sprels', action='store_true', default=False)

    # Dropout Param
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--feat_dropout', type=float, default=0.3)

    # Submision configuration
    parser.add_argument('--test', action='store_true', default=False)
    parser.add_argument("--submit", action='store_true', default=False)
    parser.add_argument('--no_backtrack', action='store_true', default=False)
    parser.add_argument('--detailed_output', action='store_true', default=False)

    # Training Configurations
    parser.add_argument(
        '--optim', type=str, default='rms',
        choices=['rms', 'adam', 'adamW', 'sgd']
    )    # rms, adam
    parser.add_argument('--lr', type=float, default=0.00001, help="the learning rate")
    parser.add_argument('--decay', dest='weight_decay', type=float, default=0.)
    parser.add_argument(
        '--feedback', type=str, default='sample',
        help='How to choose next position, one of ``teacher``, ``sample`` and ``argmax``'
    )
    parser.add_argument('--epsilon', type=float, default=0.1, help='')

    # Model hyper params:
    parser.add_argument("--angle_feat_size", type=int, default=4)
    parser.add_argument('--image_feat_size', type=int, default=2048)
    parser.add_argument('--obj_feat_size', type=int, default=0)
    parser.add_argument('--views', type=int, default=36)

    # # A2C
    parser.add_argument("--gamma", default=0.9, type=float, help='reward discount factor')
    parser.add_argument(
        "--normalize", dest="normalize_loss", default="total", 
        type=str, help='batch or total'
    )
    parser.add_argument('--train_alg', 
        choices=['imitation', 'dagger'], 
        default='imitation'
    )

    parser.add_argument('--max_traj_num', type=int, default=100)

    # IR2R (Iterative R2R) benchmark -- reuses the GR-DUET memory model with
    # per-tour memory reset instead of per-scene (GSA-R2R). Leaves the GSA-R2R
    # code path untouched when --ir2r is not set.
    parser.add_argument('--ir2r', action='store_true', default=False,
                        help='run the IR2R benchmark instead of GSA-R2R')
    parser.add_argument('--ir2r_eval_splits', nargs='+', default=['val_unseen'],
                        help='IR2R splits to validate on during training')
    parser.add_argument('--val_every', type=int, default=1,
                        help='run IR2R validation every N log intervals (saves eval time)')
    parser.add_argument('--ir2r_max_tours', type=int, default=0,
                        help='debug: cap tours per eval split (0 = all)')
    # contribution-3 IR2R-User: eval custom IR2R tour-file variants (styled / SCFE-rewritten)
    parser.add_argument('--ir2r_custom_splits', type=str, default='',
                        help='comma-separated IR2R split names to eval (overrides the hardcoded '
                             'val_seen,val_unseen in test mode); loads ir2r_<split>.json')
    parser.add_argument('--ir2r_dir_override', type=str, default='',
                        help='load IR2R tour files from this dir instead of the default IR2R dir')

    # SceneScribe probe (P0 go/no-go): prepend a self-written, human-readable
    # scene "cheat-sheet" (room labels of viewpoints visited so far in this
    # scene/tour) as a second text segment before the instruction. Everything is
    # gated by --use_skc; when off the language path is byte-identical to the
    # GR-DUET baseline.
    parser.add_argument('--use_skc', action='store_true', default=False,
                        help='enable the Scene Knowledge Card (SceneScribe probe)')
    parser.add_argument('--skc_room_labels', type=str, default=None,
                        help='path to room_labels.json produced by build_room_labels.py')
    parser.add_argument('--skc_max_len', type=int, default=64,
                        help='max card tokens (WordPiece) prepended to the instruction')
    parser.add_argument('--skc_max_rooms', type=int, default=12,
                        help='max distinct rooms listed in the card')
    parser.add_argument('--skc_min_margin', type=float, default=0.0,
                        help='drop room labels whose CLIP top1-top2 margin is below this')
    parser.add_argument('--skc_style', action='store_true', default=False,
                        help='also append a one-line per-scene instruction-style note')

    # contribution-3 Gate-0 (user-style headroom probe): override the hardcoded
    # GSA-R2R val splits, dump per-episode success flags, and optionally subsample
    # a fixed (path-aligned) prefix of paths per scan to keep the probe cheap.
    # All inert when --gsa_val_splits is empty (GSA-R2R path byte-identical).
    parser.add_argument('--gsa_val_splits', type=str, default='',
                        help='comma-separated GSA-R2R env names to eval (e.g. '
                             'Validation_Residential_User_child); empty=default hardcoded list')
    parser.add_argument('--gsa_subsample_per_scan', type=int, default=0,
                        help='cap paths per scan to the first N (file order, path-aligned across users); 0=all')
    parser.add_argument('--per_episode_dir', type=str, default='',
                        help='if set, dump {instr_id: success} per env to this dir (Gate-0)')
    parser.add_argument('--gsa_rewrite_file', type=str, default='',
                        help='Gate-1: json {instr_id: canonical_text}; re-tokenizes those '
                             'instructions with bert-base-uncased and RESTRICTS eval to them')
    # DUET-style baseline: reset the topological graph memory EVERY episode (no
    # cross-episode/per-scene retention) -> GR-DUET weights behave like vanilla DUET.
    parser.add_argument('--no_memory', action='store_true', default=False,
                        help='reset gmaps per episode at test (DUET-style, no persistent memory)')
    # Exp-3 navigator-FT baseline: replace the standard R2R train split with a per-user
    # styled annotation json (path to a GSA-format list) so the navigator fine-tunes on
    # that user's style. Inert when empty (no behavior change to existing runs).
    parser.add_argument('--gsa_train_file', type=str, default='',
                        help='Exp-3 FT: path to a GSA-format json; overrides the train split')
    parser.add_argument('--r2r_official_splits', type=str, default='',
                        help='comma-separated classic R2R splits to eval, e.g. val_unseen; '
                             'uses annotations/R2R_<split>.json plus pretrain_map encodings')
    parser.add_argument('--r2r_max_episodes', type=int, default=0,
                        help='debug: cap classic R2R official eval episodes per split (0 = all)')

    args, _ = parser.parse_known_args()

    args = postprocess_args(args)

    return args


def postprocess_args(args):
    ROOTDIR = args.root_dir

    # Setup input paths
    if args.ir2r or getattr(args, 'r2r_official_splits', ''):
        # IR2R is plain R2R = MP3D only; use the classic-key MP3D feature file
        # (the hm3d_gibson file keys MP3D under numbered scan ids that do NOT
        # match the classic MP3D scan ids the R2R/IR2R annotations use).
        args.img_ft_file = os.path.join('../datasets', 'R2R', 'features', 'clip_vit-b16_mp3d_original.hdf5')
    else:
        args.img_ft_file = os.path.join('../datasets', 'R2R', 'features', 'clip_vit-b16_mp3d_hm3d_gibson.hdf5')

    args.connectivity_dir = os.path.join('../datasets', 'R2R', 'connectivity')
    args.scan_data_dir = os.path.join(ROOTDIR, 'Matterport3D', 'v1_unzip_scans')

    args.anno_dir = os.path.join(ROOTDIR, 'R2R', 'annotations', 'ESA_Dataset')
    # IR2R materialized tours (produced by scripts/build_ir2r.py)
    args.ir2r_dir = os.path.join(ROOTDIR, 'R2R', '..', 'IR2R')
    if getattr(args, 'ir2r_dir_override', ''):
        args.ir2r_dir = args.ir2r_dir_override
    args.ir2r_enc_dir = os.path.join(ROOTDIR, 'R2R', 'annotations', 'pretrain_map')

    # Build paths
    args.ckpt_dir = os.path.join(args.output_dir, 'ckpts')
    args.log_dir = os.path.join(args.output_dir, 'logs')
    args.pred_dir = os.path.join(args.output_dir, 'preds')

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.ckpt_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(args.pred_dir, exist_ok=True)

    return args
