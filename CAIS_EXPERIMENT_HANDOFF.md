# CAIS Experiment Handoff

Snapshot date: 2026-07-06 UTC.

This file is for the next supervising agent. The user's current goal is to
monitor and judge the CAIS selector experiments, not to restart from scratch.

## Role

You are responsible for supervising experiment validity and interpreting results.
Do not silently change selector rules after seeing `val_unseen` results. The
selector maps listed below have already been generated; treat their SHA256 hashes
as the audit trail.

Main scientific question:

```text
Does a Counterfactual Agent-Interface Selector (CAIS) choose safer
agent-specific instruction interfaces than a universal rewrite?
```

## Hard Rules

1. Do not use `val_unseen` success, fixed/broke, or summaries to tune selector
   rules.
2. Do not overwrite completed result directories unless the user explicitly asks.
3. For any bridge run, verify both total records and unique episode ids.
4. Official VLN-CE results are valid only when `_episodes == 1839`.
5. Uni-NaVid old results under `experiments/cais_uninavid_full` are invalid for
   formal claims because chunking duplicated and missed episodes. Use
   `experiments/cais_uninavid_fixed_full` and selector-specific outputs instead.

## Current Selector Maps

All three CAIS-v0 selector maps now exist:

```text
experiments/cais_selectors/navie_vla_cais_navila_selector.json
experiments/cais_selectors/navie_vla_cais_uninavid_selector.json
experiments/cais_selectors/navie_vla_cais_vlnce_selector.json
```

Audit hashes and distributions:

```text
NaVILA selector:
  sha256 = 045e1d33cb672286d360c40672f1cb6a0e89356a9126303d79cc9fd568b16b91
  distribution = c03:1603, c04:162, c02:39, c00:35

Uni-NaVid selector:
  sha256 = 90366566f52e96db8162e415981fdfbf157f7f5440a16821de65a392dfce31f2
  distribution = c02:1412, c01:118, c00:309

Official VLN-CE selector:
  sha256 = 0885c5b5c5979dfaee7f9be5892bdb032461d393ac8fe01c5e07912a5278de3c
  distribution = c00:1721, c01:118
```

Debug files:

```text
experiments/cais_selectors/navie_vla_cais_navila_selection_debug.json
experiments/cais_selectors/navie_vla_cais_uninavid_selection_debug.json
experiments/cais_selectors/navie_vla_cais_vlnce_selection_debug.json
```

## Running Processes At Handoff

Run this first to refresh:

```bash
ps -eo pid,ppid,etime,stat,cmd | rg -i 'cais|navila|uninavid|vlnce|bridge_eval|action_server|run_navie|vlnce_run_eval' || true
```

At the snapshot, these were running:

```text
Official VLN-CE CAIS selector full eval:
  parent: bash scripts/run_navie_vlnce_eval.sh
  result dir: experiments/cais_vlnce_full/results_navie_vla_cais_vlnce
  log: experiments/cais_vlnce_full/results_navie_vla_cais_vlnce/eval.log
  status at snapshot: early in 1839-episode eval, around 139/1839 in log tail.

Uni-NaVid selector probe:
  output: experiments/cais_uninavid_selector_full/probe_default/val_unseen_3-0_20.json
  logs:
    experiments/cais_uninavid_selector_full/probe_default/logs/eval.log
    experiments/cais_uninavid_selector_full/probe_default/logs/actor.log
  status at snapshot: actor loaded, bridge eval just initialized dataset.
```

Do not kill these unless the user asks or a process is clearly hung and you have
evidence from logs.

## Completed Valid Results

### NaVILA Ablation

Valid full `val_unseen`, 1839 unique episodes per arm:

```text
work root: experiments/cais_navila_full
summary: experiments/cais_navila_full/navie_vla_summary.txt
```

Full table recomputed with c04 included:

```text
c00 SR 0.3736 / SPL 0.3367 / nDTW 0.5496 / D2G 6.2424 / OSR 0.4356
c01 SR 0.3703 / SPL 0.3328 / nDTW 0.5523 / D2G 6.2187 / OSR 0.4394 / fixed-broke 28/34
c02 SR 0.4008 / SPL 0.3604 / nDTW 0.5630 / D2G 6.0321 / OSR 0.4655 / fixed-broke 145/95
c03 SR 0.4339 / SPL 0.3947 / nDTW 0.5729 / D2G 6.1290 / OSR 0.4970 / fixed-broke 253/142
c04 SR 0.4383 / SPL 0.3944 / nDTW 0.5744 / D2G 6.1121 / OSR 0.5079 / fixed-broke 264/145
```

Interpretation:

```text
NaVILA strongly prefers route-order interfaces. c04 is best SR; c03 is close
and has slightly fewer broke cases.
```

NaVILA CAIS selector:

```text
selector dataset/logs exist under:
  experiments/cais_navila_selector_datasets/
  experiments/cais_navila_selector_full/

At snapshot, no selector result JSON was visible in find output. Check whether
result chunks exist before making any claim:
  experiments/cais_navila_selector_full/results_navie_vla_cais_navila/val_unseen_4-0.json
  ...
  val_unseen_4-3.json
```

If missing, this selector eval still needs to be run or resumed.

### Official VLN-CE Ablation

Valid full `val_unseen`, `_episodes=1839` for c00-c04:

```text
work root: experiments/cais_vlnce_full
summary: experiments/cais_vlnce_full/navie_vla_vlnce_summary.txt
```

Table:

```text
c00 SR 0.3013 / SPL 0.2813 / nDTW 0.5104 / D2G 7.3656 / OSR 0.3709
c01 SR 0.3083 / SPL 0.2873 / nDTW 0.5105 / D2G 7.3578 / OSR 0.3801 / fixed-broke 32/19
c02 SR 0.3013 / SPL 0.2789 / nDTW 0.5064 / D2G 7.4004 / OSR 0.3806 / fixed-broke 107/107
c03 SR 0.2751 / SPL 0.2495 / nDTW 0.4751 / D2G 7.7319 / OSR 0.3736 / fixed-broke 181/229
c04 SR 0.2844 / SPL 0.2567 / nDTW 0.4786 / D2G 7.7691 / OSR 0.3785 / fixed-broke 183/214
```

Interpretation:

```text
Official VLN-CE prefers conservative stop-cue behavior. c03/c04 are negative
transfer. This is strong evidence for agent-specific instruction preferences.
```

Official VLN-CE CAIS selector:

```text
Currently running at handoff.
Expected result file:
  experiments/cais_vlnce_full/results_navie_vla_cais_vlnce/stats_ckpt_0_val_unseen.json
```

When it finishes, verify and summarize with:

```bash
cd /home/kj/GSA_family/contribution3
PY=/home/kj/anaconda3/envs/gsavln/bin/python
ROOT=/home/kj/GSA_family/contribution3
WORK=$ROOT/experiments/cais_vlnce_full

"$PY" "$ROOT/scripts/navie_vln_family_summary.py" \
  --raw "$WORK/results_navie_vla_c00" \
  --raw-name navie_vla_c00 \
  --split val_unseen \
  --mode official \
  --metrics success spl ndtw distance_to_goal oracle_success \
  --arm "navie_vla_c01=$WORK/results_navie_vla_c01" \
  --arm "navie_vla_c04=$WORK/results_navie_vla_c04" \
  --arm "navie_vla_cais_vlnce=$WORK/results_navie_vla_cais_vlnce" \
  | tee "$WORK/navie_vla_cais_selector_summary.txt"
```

Success criterion:

```text
selector SR >= c00 SR 0.3013, and selector avoids the c04 drop.
```

Because this selector chooses only c00/c01, expected behavior should be close to
or better than c00, possibly close to c01 but with lower risk.

### Uni-NaVid Fixed Ablation

Old invalid result directory:

```text
experiments/cais_uninavid_full
```

Do not use it for formal claims. It had 1839 records but fewer unique episode
ids per arm.

Valid fixed directory:

```text
experiments/cais_uninavid_fixed_full
```

Completed valid arms:

```text
c00: total 1839, unique 1839, SR 0.5052
c01: total 1839, unique 1839, SR 0.5041
```

Summary for completed fixed arms:

```text
c00 SR 0.5052 / SPL 0.4567 / nDTW 0.6117 / D2G 5.4994 / OSR 0.5623
c01 SR 0.5041 / SPL 0.4541 / nDTW 0.6060 / D2G 5.5900 / OSR 0.5704 / fixed-broke 95/97
```

At snapshot, `c02` fixed full was not present in
`experiments/cais_uninavid_fixed_full/results_navie_vla_c02`; previous c02
processes were no longer visible. It may have failed or been superseded. Do not
claim c02-c04 fixed ablation complete unless you verify:

```text
results_navie_vla_c02/val_unseen_3-0.json ... 3-2.json
results_navie_vla_c03/val_unseen_3-0.json ... 3-2.json
results_navie_vla_c04/val_unseen_3-0.json ... 3-2.json
```

Uni-NaVid selector:

```text
selector dataset exists:
  experiments/cais_uninavid_selector_datasets/R2R_VLNCE_navie_vla_cais_uninavid

At snapshot, only a 20-episode probe was running under:
  experiments/cais_uninavid_selector_full/probe_default

Full selector eval is not complete unless these exist:
  experiments/cais_uninavid_selector_full/results_navie_vla_cais_uninavid/val_unseen_3-0.json
  val_unseen_3-1.json
  val_unseen_3-2.json
```

After full selector eval, verify:

```bash
cd /home/kj/GSA_family/contribution3
python - <<'PY'
import json, pathlib
root = pathlib.Path("/home/kj/GSA_family/contribution3")
for arm in ["navie_vla_c00", "navie_vla_cais_uninavid"]:
    d = root / "experiments/cais_uninavid_selector_full" / f"results_{arm}"
    keys = []
    for i in range(3):
        obj = json.load(open(d / f"val_unseen_3-{i}.json"))
        keys.extend(map(str, obj.keys()))
    print(arm, "total", len(keys), "unique", len(set(keys)))
PY
```

Both total and unique must be 1839.

Then summarize:

```bash
cd /home/kj/GSA_family/contribution3
PY=/home/kj/anaconda3/envs/gsavln/bin/python
ROOT=/home/kj/GSA_family/contribution3

"$PY" "$ROOT/scripts/navie_vln_family_summary.py" \
  --raw "$ROOT/experiments/cais_uninavid_selector_full/results_navie_vla_c00" \
  --raw-name navie_vla_c00 \
  --split val_unseen \
  --total-chunks 3 \
  --mode bridge \
  --metrics success spl ndtw distance_to_goal oracle_success \
  --arm "navie_vla_cais_uninavid=$ROOT/experiments/cais_uninavid_selector_full/results_navie_vla_cais_uninavid" \
  | tee "$ROOT/experiments/cais_uninavid_selector_full/navie_vla_cais_selector_summary.txt"
```

## Useful Monitoring Commands

### Running Processes

```bash
ps -eo pid,ppid,etime,stat,cmd | rg -i 'cais|navila|uninavid|vlnce|bridge_eval|action_server|run_navie|vlnce_run_eval' || true
```

### Log Tails

```bash
tail -80 experiments/cais_vlnce_full/results_navie_vla_cais_vlnce/eval.log
tail -80 experiments/cais_uninavid_selector_full/probe_default/logs/eval.log
tail -80 experiments/cais_uninavid_selector_full/probe_default/logs/actor.log
```

### Search For Failures

```bash
rg -n "Traceback|Error|Exception|Killed|CUDA|No such|Connection|HTTP|timeout|refused|Segmentation|KeyboardInterrupt|Terminated|Address already" \
  experiments/cais_* 2>/dev/null
```

### Bridge Coverage Check

```bash
cd /home/kj/GSA_family/contribution3
python - <<'PY'
import json, pathlib
root=pathlib.Path("/home/kj/GSA_family/contribution3")
checks=[
    ("cais_navila_full",4),
    ("cais_navila_selector_full",4),
    ("cais_uninavid_fixed_full",3),
    ("cais_uninavid_selector_full",3),
]
for system,chunks in checks:
    base=root/"experiments"/system
    if not base.exists():
        continue
    print("\\n##", system)
    for d in sorted(base.glob("results_navie_vla_*")):
        total=0; keys=[]; missing=[]; succ=[]
        for i in range(chunks):
            p=d/f"val_unseen_{chunks}-{i}.json"
            if not p.exists():
                missing.append(p.name); continue
            obj=json.load(open(p)); total += len(obj); keys.extend(map(str,obj.keys()))
            succ.extend(v.get("success") for v in obj.values() if isinstance(v,dict) and isinstance(v.get("success"),(int,float)))
        sr = round(sum(succ)/len(succ),4) if succ else None
        print(d.name, "total", total, "unique", len(set(keys)), "missing", missing, "sr", sr)
PY
```

### Official VLN-CE Episode Check

```bash
cd /home/kj/GSA_family/contribution3
python - <<'PY'
import json, pathlib
root=pathlib.Path("/home/kj/GSA_family/contribution3")
base=root/"experiments/cais_vlnce_full"
for d in sorted(base.glob("results_navie_vla_*")):
    p=d/"stats_ckpt_0_val_unseen.json"
    if not p.exists():
        print(d.name, "MISSING")
        continue
    obj=json.load(open(p))
    print(d.name, "success", obj.get("success"), "episodes", len(obj.get("_episodes", {})))
PY
```

## How To Judge The CAIS Selector

For each agent, compare selector to the right baselines:

```text
NaVILA:
  Must be >= c00.
  Strong if close to c04 SR 0.4383 while reducing broke below c04's 145.

Official VLN-CE:
  Must be >= c00 SR 0.3013.
  Strong if it avoids c04 negative transfer and is close to c01 SR 0.3083.

Uni-NaVid:
  Must have total=unique=1839 first.
  Compare against fixed c00 SR 0.5052.
  Strong if selector >= c00 or at least avoids meaningful negative transfer.
```

Important framing:

```text
The ablations already support the claim that different frozen agents prefer
different instruction interfaces. The selector result is needed to claim that
CAIS actually solves the selection problem.
```

## Current Paper-Level Interpretation

Evidence already strong:

```text
NaVILA prefers c03/c04 route-order interfaces.
Official VLN-CE prefers conservative c01 and is harmed by c03/c04.
Uni-NaVid c01 is near-neutral after fixed chunking; remaining results pending.
```

Still missing at handoff:

```text
Full NaVILA selector result.
Full Official VLN-CE selector result, currently running.
Full Uni-NaVid selector result; only probe was running at snapshot.
Uni-NaVid fixed c02-c04, if needed for complete ablation.
```

Do not tell the user CAIS is proven until selector arms finish and pass coverage
checks.
