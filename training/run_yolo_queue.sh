#!/bin/bash
# 한 GPU에서 개선 실험을 차례로 돌린다. 사용: run_yolo_queue.sh <gpu> <dataset> <tag=JSON> ...
# 이미 val_summary.json이 있는 실험은 건너뛴다.
gpu=$1; ds=$2; shift 2
cd ~/apple_p3/weights
for item in "$@"; do
  tag="${item%%=*}"; json="${item#*=}"
  [ -f ../runs/${ds}_${tag}_s0/val_summary.json ] && continue
  ~/anaconda3/envs/detection/bin/python ../training/train_yolo.py $ds $gpu 0 $tag "$json" > ../logs/${ds}_${tag}_s0.log 2>&1
done
