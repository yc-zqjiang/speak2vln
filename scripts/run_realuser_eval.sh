#!/bin/bash
# Build IR2R variants for the real-user arms (pooled + 5 per-participant, safe names) and eval the
# frozen best_ir2r on each, single-GPU, 4 in parallel. Canonical baseline = existing `standard` arm.
set -e
C2=/home/kj/GSA_family/contribution2
ST=$C2/experiments/realuser_study
PY=/home/kj/anaconda3/envs/gsavln/bin/python

# copy per-participant styled jsons -> SAFE names (no spaces): styled/ru_p{i}.json ; write manifest {arm: id}
$PY - <<'PYEOF'
import json, glob, shutil, os
ST='/home/kj/GSA_family/contribution2/experiments/realuser_study'
parts=sorted(p for p in glob.glob(f'{ST}/styled/styled_*.json') if 'pooled' not in p)
shutil.copy(f'{ST}/styled/styled_pooled.json', f'{ST}/styled/ru_pooled.json')
man={'ru_pooled':'POOLED'}
for i,p in enumerate(parts,1):
    shutil.copy(p, f'{ST}/styled/ru_p{i}.json')
    man[f'ru_p{i}']=os.path.basename(p)[len('styled_'):-len('.json')]
json.dump(man, open(f'{ST}/arm_manifest.json','w'), indent=2)
print('arms:', list(man.items()))
PYEOF

i=0
for arm in ru_pooled ru_p1 ru_p2 ru_p3 ru_p4 ru_p5; do
  gpu=$(( i % 4 ))
  echo "[gpu$gpu] build+eval $arm"
  $PY $C2/scripts/build_ir2r_variant.py $ST/styled/$arm.json $arm
  ( ARM=$arm GPU=$gpu bash $C2/scripts/run_ir2r_eval_arm.sh > $ST/eval_$arm.log 2>&1 ) &
  i=$(( i + 1 ))
  if (( i % 4 == 0 )); then wait; fi
done
wait
echo "ALL REAL-USER EVALS DONE"
