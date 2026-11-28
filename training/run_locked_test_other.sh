#!/bin/bash
cd ~/apple_p3
PY=~/anaconda3/envs/detection/bin/python
FPY=$1
a() {  # GPU 2: 탐지 AL(혼자 써야 NMS 경고가 없다) -> 꽃 온도 -> 분류 AL 저예산 설정
  for s in 0 1 2; do CUDA_VISIBLE_DEVICES=2 $PY training/al_detection_test.py $s > logs/locked_test_al_detection_s$s.log 2>&1; done
  mkdir -p runs/lstm_flower_baseline/weights_before_test
  cp -n runs/lstm_flower_baseline/*.pt runs/lstm_flower_baseline/weights_before_test/
  (cd training && $FPY train_lstm_flower.py 2 --test > ../logs/locked_test_flower_baseline.log 2>&1 \
     && $FPY train_lstm_flower_variants.py 2 --test > ../logs/locked_test_flower_variants.log 2>&1)
  for s in 0 1 2 3 4 5 6 7 8 9; do $PY training/al_classification.py 2 $s low --test > logs/locked_test_al_cls_low_s$s.log 2>&1; done
}
b() { for s in 0 1 2 3 4 5 6 7 8 9; do $PY training/al_classification.py 0 $s main --test > logs/locked_test_al_cls_main_s$s.log 2>&1; done; }
a &
b &
wait
echo done > logs/locked_test_other.done
