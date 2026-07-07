#!/bin/bash
# Evaluate one universal-converger rewrite arm with the exact styled-baseline
# navigator setting: official GR-DUET checkpoint + no-memory.
set -euo pipefail

C2=/home/kj/GSA_family/contribution3
USER_=${USER_:?set USER_=child|keith|moira|rachel|sheldon}
TAG=${TAG:?set TAG=<arm tag>}
REWRITE=${REWRITE:-$C2/experiments/universal_converger/gsa_vln/rewrites/${TAG}.json}
OUT=${OUT:-$C2/experiments/universal_converger/gsa_vln}
CKPT=${CKPT:-$C2/official_ckpt/gsa_r2r_grduet_finetuned.pt}
REGION=${REGION:-Residential}
NO_MEMORY=${NO_MEMORY:-1}
GPUS=${GPUS:-0}
export PYTHONPATH=/home/kj/Matterport3DSimulator/build:${PYTHONPATH:-}

if [ "$CKPT" != "$C2/official_ckpt/gsa_r2r_grduet_finetuned.pt" ]; then
  echo "run_uc_eval.sh refuses non-official checkpoint: $CKPT" >&2
  exit 2
fi
if [ -z "$NO_MEMORY" ]; then
  echo "run_uc_eval.sh requires NO_MEMORY=1/non-empty" >&2
  exit 2
fi
if [ ! -f "$REWRITE" ]; then
  echo "rewrite file not found: $REWRITE" >&2
  exit 2
fi

REGION=$REGION \
USER_=$USER_ \
TAG=$TAG \
OUT=$OUT \
CKPT=$CKPT \
NO_MEMORY=$NO_MEMORY \
GPUS=$GPUS \
REWRITE=$REWRITE \
bash "$C2/scripts/run_gate1.sh"
