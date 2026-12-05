#!/bin/bash
cd ~/apple_p3/weights
PY=~/anaconda3/envs/detection/bin/python
g=$1; shift
for s in "$@"; do
  [ -f ../runs/rev1_al_newvisit/s${s}.json ] || CUDA_VISIBLE_DEVICES=$g $PY ../training/rev1/al_detection_newvisit.py 0 $s > ../logs/rev1/newvisit_s${s}.log 2>&1
done
