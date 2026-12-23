#!/bin/bash
# Day-1 GPU queue (sequential: two jobs at once halve each other's speed on the Thor).
cd "$(dirname "$0")/.." && PY=.venv/bin/python
J=runs/s0_joint_sh1_n20000_s0.pt; A=runs/s0_act_sh1_n20000_s0.pt; O=runs/s0_eval.jsonl
CONDS=nominal,pushL,pushR,jumpR,glitchL
[ -f $A ] || $PY scripts/s0_train.py --joint 0 --seed 0 --steps 40000 > runs/train_act_s0.log 2>&1
$PY scripts/s0_eval.py --ckpt $J --thr 0.5 --phis 0,16 --conds $CONDS --out $O \
  --arms "wedge:g=1;wedge:g=0.5;wedge:g=0.3;wedge:g=0.2;wedge:g=0.3,d=7;wedge:g=0.3,d=11;wedge:g=0.3,zmask;chunk8" > runs/eval_joint_s0.log 2>&1
$PY scripts/s0_eval.py --ckpt $A --phis 0,16 --conds $CONDS --out $O \
  --arms "wedge:g=1;wedge:g=0.5;wedge:g=0.3;wedge:g=0.2;wedge:g=0.3,d=7,oracle;wedge:g=0.3,d=11,oracle;chunk8" > runs/eval_act_s0.log 2>&1
for C in $J $A; do $PY scripts/s0_eval.py --ckpt $C --arms chunk1 --phis 0,16 --conds nominal,pushR --B 1000 --out $O >> runs/eval_chunk1_s0.log 2>&1; done
$PY scripts/thor_profile.py > runs/thor_profile.log 2>&1
$PY scripts/s0_tmaze.py --seeds 1,2 > runs/tmaze_s12.log 2>&1
echo QUEUE DONE
