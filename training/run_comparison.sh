#!/bin/bash
cd ~/apple_p3/weights
PY=~/anaconda3/envs/detection/bin/python
declare -A CONF=(
  [yolov5m]='{"weights": "yolov5mu.pt"}'
  [yolo11m]='{"weights": "yolo11m.pt"}'
  [rtdetr]='{"weights": "rtdetr-l.pt", "batch": 4}'
)
job() {  # job <gpu> <dataset> <seed> <tag>
  local gpu=$1 ds=$2 seed=$3 tag=$4
  [ -f ../runs/${ds}_${tag}_s${seed}/val_summary.json ] && return
  rm -rf ../runs/${ds}_${tag}_s${seed}   # 중단된 실행의 남은 폴더(끝난 실험은 위에서 건너뛴다)
  $PY ../training/train_yolo.py $ds $gpu $seed $tag "${CONF[$tag]}" > ../logs/${ds}_${tag}_s${seed}.log 2>&1
}
queue() {  # queue <gpu> <짝수|홀수 번째 작업>
  local gpu=$1 pick=$2 n=0
  for seed in 0 1 2; do for tag in yolov5m yolo11m rtdetr; do for ds in optima erwiam_within erwiam_within_merged; do
    if [ $((n % 2)) -eq $pick ]; then job $gpu $ds $seed $tag; fi
    n=$((n + 1))
  done; done; done
}
queue $1 0 &
queue $2 1 &
wait
echo done > ../logs/comparison.done
