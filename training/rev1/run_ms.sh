#!/bin/bash
cd ~/apple_p3
PY=~/anaconda3/envs/detection/bin/python
$PY training/rev1/ms_detection.py prep > logs/rev1/ms.log 2>&1
for s in 0 1 2; do for b in b1 b2 b3; do
  [ -f runs/optima_ms_${b}_baseline_s$s/val_summary.json ] || (cd weights && CUDA_VISIBLE_DEVICES=$1 $PY ../training/train_yolo.py optima_ms_$b 0 $s baseline '{"imgsz": 704}' >> ../logs/rev1/ms_train.log 2>&1)
done; done
[ -f runs/rev1_ms/ms_detection.json ] || CUDA_VISIBLE_DEVICES=$1 $PY training/rev1/ms_detection.py eval 0 >> logs/rev1/ms.log 2>&1
