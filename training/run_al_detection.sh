#!/bin/bash
# 탐지 액티브러닝: 앞선 학습(YOLO 개선, 장수 미세조정)이 끝나면 시드 0,1,2를 GPU 0,1,2에서 돌린다.
cd ~/apple_p3
while pgrep -f "[r]un_jangsu_ft|[r]un_yolo_queue" > /dev/null; do sleep 60; done
cd weights
for s in 0 1 2; do
  [ -f ../runs/al_detection/s${s}.json ] || ~/anaconda3/envs/detection/bin/python ../training/al_detection.py $s $s > ../logs/al_detection_s${s}.log 2>&1 &
done
wait
