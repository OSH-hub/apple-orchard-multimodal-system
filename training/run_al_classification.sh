#!/bin/bash
cd ~/apple_p3
export HF_HUB_OFFLINE=1
for s in 0 1 2 3 4 5 6 7 8 9; do for t in main low; do
  [ -f runs/al_classification/${t}_s${s}.json ] || ~/anaconda3/envs/detection/bin/python training/al_classification.py $1 $s $t >> logs/al_classification.log 2>&1
done; done
