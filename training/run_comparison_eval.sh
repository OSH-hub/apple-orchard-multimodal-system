#!/bin/bash
cd ~/apple_p3
PY=~/anaconda3/envs/detection/bin/python
until [ -f logs/comparison.done ]; do sleep 60; done
for seed in 0 1 2; do
  for tag in yolov5m yolo11m rtdetr; do for ds in optima erwiam_within erwiam_within_merged; do
    CUDA_VISIBLE_DEVICES=$1 $PY training/eval_comparison.py $ds $tag 0 $seed > logs/comparison_eval_${ds}_${tag}_s${seed}.log 2>&1
  done; done
  CUDA_VISIBLE_DEVICES=$1 $PY training/eval_comparison.py optima baseline 0 $seed > logs/comparison_eval_optima_baseline_s${seed}.log 2>&1
done
echo done > logs/comparison_eval.done
