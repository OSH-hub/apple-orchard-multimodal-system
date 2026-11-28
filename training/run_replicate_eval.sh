#!/bin/bash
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
