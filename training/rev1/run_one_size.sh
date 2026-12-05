#!/bin/bash
cd ~/apple_p3
PY=~/anaconda3/envs/detection/bin/python
g=$1; ds=$2; tag=$3; seed=$4
run=runs/${ds}_${tag}_s${seed}
if [ ! -f $run/val_summary.json ]; then
  rm -rf $run $run"_val"
  (cd weights && CUDA_VISIBLE_DEVICES=$g $PY ../training/train_yolo.py $ds 0 $seed $tag "{\"weights\": \"$tag.pt\"}" > ../logs/rev1/size_${ds}_${tag}_s${seed}.log 2>&1)
fi
[ -f runs/locked_test/comparison_${ds}_${tag}_s${seed}.json ] || CUDA_VISIBLE_DEVICES=$g $PY training/eval_comparison.py $ds $tag 0 $seed > logs/rev1/size_eval_${ds}_${tag}_s${seed}.log 2>&1
echo done > logs/rev1/one_${ds}_${tag}_s${seed}.done
