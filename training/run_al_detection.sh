#!/bin/bash
cd ~/apple_p3
while pgrep -f "[r]un_jangsu_ft|[r]un_yolo_queue" > /dev/null; do sleep 60; done
cd weights
for s in 0 1 2; do
  [ -f ../runs/al_detection/s${s}.json ] || ~/anaconda3/envs/detection/bin/python ../training/al_detection.py $s $s > ../logs/al_detection_s${s}.log 2>&1 &
done
wait
