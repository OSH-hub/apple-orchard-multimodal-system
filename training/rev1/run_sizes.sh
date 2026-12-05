#!/bin/bash
cd ~/apple_p3
PY=~/anaconda3/envs/detection/bin/python
g=$1; pick=$2; wait_for=$3
until [ -f "$wait_for" ]; do sleep 120; done
n=0
for seed in 0 1 2; do for tag in yolov8n yolov8s yolo11n yolo11s; do for ds in optima erwiam_within erwiam_within_merged; do
  if [ $((n % 2)) -eq $pick ]; then
    run=runs/${ds}_${tag}_s${seed}
    if [ ! -f $run/val_summary.json ]; then
      rm -rf $run $run"_val"
      (cd weights && CUDA_VISIBLE_DEVICES=$g $PY ../training/train_yolo.py $ds 0 $seed $tag "{\"weights\": \"$tag.pt\"}" > ../logs/rev1/size_${ds}_${tag}_s${seed}.log 2>&1)
    fi
    [ -f runs/locked_test/comparison_${ds}_${tag}_s${seed}.json ] || CUDA_VISIBLE_DEVICES=$g $PY training/eval_comparison.py $ds $tag 0 $seed > logs/rev1/size_eval_${ds}_${tag}_s${seed}.log 2>&1
  fi
  n=$((n + 1))
done; done; done
echo done > logs/rev1/sizes_$pick.done
