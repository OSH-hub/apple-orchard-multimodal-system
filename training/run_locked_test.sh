#!/bin/bash
# 탐지 확정 구성의 잠금 시험 평가(평가프로토콜 4-4절). 한 번만 실행한다. 자료별로 GPU 한 장.
cd ~/apple_p3
PY=~/anaconda3/envs/detection/bin/python
run() { for s in 0 1 2; do $PY training/eval_ensemble.py $2 $1 $s test > logs/locked_test_$2_s$s.log 2>&1; done; }
run 0 erwiam_within &
run 1 erwiam_primary &
run 2 optima &
wait
echo done > logs/locked_test.done
