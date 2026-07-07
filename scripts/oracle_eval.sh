#!/bin/bash
cd /home/kj/GSA_family/contribution2
# users -> GPU: moira g0, sheldon g1, keith g2, child g3, rachel g0(after moira)
declare -A G=( [moira]=0 [sheldon]=1 [keith]=2 [child]=3 [rachel]=0 )
for u in moira sheldon keith child rachel; do
  ( REGION=Residential USER_=$u TAG=oracle_$u GPUS=${G[$u]} \
      REWRITE=/home/kj/GSA_family/contribution2/experiments/exp3/${u}_oracle_test.json \
      bash scripts/run_gate1.sh > experiments/exp3/oracle_eval_${u}.log 2>&1 && echo "OK $u" || echo "FAIL $u" ) &
  # stagger so rachel waits for moira's GPU0; small sleep to order
  [ "$u" = "child" ] && wait
done
wait
echo "===== ORACLE EVALS DONE ====="
/home/kj/anaconda3/envs/gsavln/bin/python scripts/build_table.py
