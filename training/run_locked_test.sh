#!/bin/bash
cd ~/apple_p3
PY=~/anaconda3/envs/detection/bin/python
run() { for s in 0 1 2; do $PY training/eval_ensemble.py $2 $1 $s test > logs/locked_test_$2_s$s.log 2>&1; done; }
run 0 erwiam_within &
run 1 erwiam_primary &
run 2 optima &
wait
echo done > logs/locked_test.done
