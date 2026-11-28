#!/bin/bash
gpu=$1; ds=$2; shift 2
cd ~/apple_p3/weights
for item in "$@"; do
  tag="${item%%=*}"; json="${item#*=}"
  [ -f ../runs/${ds}_${tag}_s0/val_summary.json ] && continue
  ~/anaconda3/envs/detection/bin/python ../training/train_yolo.py $ds $gpu 0 $tag "$json" > ../logs/${ds}_${tag}_s0.log 2>&1
done
