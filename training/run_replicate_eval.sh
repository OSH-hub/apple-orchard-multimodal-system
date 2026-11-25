#!/bin/bash
# 반복 학습(run_replicates.sh)이 끝나면 시드 0~2의 묶음·신뢰구간 평가를 돌린다(평가프로토콜 4-4절). 검증 분할만.
# GPU를 학습과 나눠 쓰면 NMS 시간 제한 경고가 나므로 학습이 끝난 뒤 자료별로 GPU 한 장씩 쓴다.
cd ~/apple_p3
PY=~/anaconda3/envs/detection/bin/python
while [ ! -f logs/replicates.done ]; do sleep 60; done
run() {  # run <gpu> <dataset>
  for s in 0 1 2; do $PY training/eval_ensemble.py $2 $1 $s > logs/ens_$2_s$s.log 2>&1; done
}
run 0 erwiam_within &
run 1 erwiam_primary &
run 2 optima &
wait
mkdir -p runs/environment/yolo_args
for d in runs/*_s[12]; do [ -f $d/args.yaml ] && cp $d/args.yaml runs/environment/yolo_args/$(basename $d).yaml; done
echo done > logs/replicate_eval.done
