#!/usr/bin/env bash
# Rebuild the Stage 0 results from nothing (checkpoints and run logs are not in git).
#   ./reproduce.sh quick    one short training + a small eval, about 10 min on a 4090-class GPU: checks the install
#   ./reproduce.sh stage0   both 40k-step seed-0 models, the full eval grid, T-maze seeds 0-2, query-mode check
#   ./reproduce.sh audit    fetch the open public bimanual datasets (4.7 GB) and rerun the asynchrony audit
#   ./reproduce.sh profile  latency profile of encoder + denoiser on this machine's GPU
# Run jobs one at a time: two on one GPU roughly halve each other's speed.
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
mkdir -p runs
J=runs/s0_joint_sh1_n20000_s0.pt; A=runs/s0_act_sh1_n20000_s0.pt
CONDS=nominal,pushL,pushR,jumpR,glitchL

case "${1:-quick}" in
quick)
  $PY scripts/s0_train.py --joint 1 --seed 0 --steps 4000 --out runs/quick_joint.pt
  $PY scripts/s0_eval.py --ckpt runs/quick_joint.pt --phis 0 --conds nominal,pushR --B 500 --out runs/quick_eval.jsonl \
    --arms "chunk1;wedge:g=1;wedge:g=0.3;wedge:g=0.3,d=7" --thr 0.5
  $PY scripts/s0_table.py runs/quick_eval.jsonl
  ;;
stage0)
  [ -f $J ] || $PY scripts/s0_train.py --joint 1 --seed 0 --steps 40000
  [ -f $A ] || $PY scripts/s0_train.py --joint 0 --seed 0 --steps 40000
  O=runs/s0_eval.jsonl
  $PY scripts/s0_eval.py --ckpt $J --thr 0.5 --phis 0,16 --conds $CONDS --out $O \
    --arms "wedge:g=1;wedge:g=0.5;wedge:g=0.3;wedge:g=0.2;wedge:g=0.3,d=7;wedge:g=0.3,d=11;wedge:g=0.3,zmask;chunk8"
  $PY scripts/s0_eval.py --ckpt $A --phis 0,16 --conds $CONDS --out $O \
    --arms "wedge:g=1;wedge:g=0.5;wedge:g=0.3;wedge:g=0.2;wedge:g=0.3,d=7,oracle;wedge:g=0.3,d=11,oracle;chunk8"
  for C in $J $A; do $PY scripts/s0_eval.py --ckpt $C --arms chunk1 --phis 0,16 --conds nominal,pushR --B 1000 --out $O; done
  $PY scripts/s0_eval.py --ckpt $J --phis 0,16 --conds nominal,pushR,jumpR --out runs/s0_het2.jsonl \
    --arms "wedge:gL=0.3,gR=0.2,gZ=0.2;wedge:gL=0.3,gR=0.2,gZ=0.3;wedge:gL=0.5,gR=0.2,gZ=0.2;wedge:gL=0.2,gR=0.5,gZ=0.2"
  $PY scripts/s0_table.py $O
  $PY scripts/s0_wamcheck.py $J
  $PY scripts/s0_tmaze.py --seeds 0,1,2
  ;;
audit)
  $PY scripts/data_fetch.py
  # downloaded data is untrusted: -I keeps Python from importing anything out of the data directories
  $PY -I scripts/c27_audit.py data/hf --out runs/c27
  $PY scripts/c27_summary.py runs/c27
  ;;
profile)
  $PY scripts/thor_profile.py | tee runs/gpu_profile.log
  ;;
*) echo "usage: $0 quick|stage0|audit|profile" >&2; exit 1 ;;
esac
