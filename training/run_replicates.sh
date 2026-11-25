#!/bin/bash
# 확정한 탐지 구성의 반복 실험(평가프로토콜 4-4절). 시드 1, 2로 같은 설정을 다시 학습한다.
# 사용: bash run_replicates.sh   (GPU 3장에 나눠 차례로 돈다. 끝난 실험은 건너뛴다.)
cd ~/apple_p3/weights
PY=~/anaconda3/envs/detection/bin/python
AUG='"scale": 0.9, "degrees": 15, "flipud": 0.5, "mixup": 0.15, "close_mosaic": 20'
declare -A CONF=(
  [baseline]='{}'
  [aug]="{$AUG}"
  [x]='{"weights": "yolov8x.pt", "batch": 4}'
  [i1600]='{"imgsz": 1600, "batch": 4}'
  [augx]="{\"weights\": \"yolov8x.pt\", \"batch\": 4, $AUG}"
)
job() {  # job <gpu> <dataset> <seed> <tag>
  local gpu=$1 ds=$2 seed=$3 tag=$4
  [ -f ../runs/${ds}_${tag}_s${seed}/val_summary.json ] && return
  $PY ../training/train_yolo.py $ds $gpu $seed $tag "${CONF[$tag]}" > ../logs/${ds}_${tag}_s${seed}.log 2>&1
}
small() {  # OPTIMA와 ERWIAM 주 분할의 한 시드 전체
  local gpu=$1 seed=$2
  for t in baseline aug x i1600 augx; do job $gpu optima $seed $t; done
  for t in baseline aug x i1600; do job $gpu erwiam_primary $seed $t; done
  job $gpu erwiam_primary_merged $seed baseline
}
( for t in baseline aug x; do job 0 erwiam_within 1 $t; done; job 0 erwiam_within_merged 1 baseline
  job 0 erwiam_within 2 baseline; job 0 erwiam_within 2 aug ) &
( small 1 1; job 1 erwiam_within 2 x ) &
( small 2 2; job 2 erwiam_within_merged 2 baseline ) &
wait
echo done > ../logs/replicates.done
