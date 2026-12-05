#!/bin/bash
cd ~/apple_p3
export HF_HUB_OFFLINE=1
P=~/anaconda3/envs/detection/bin/python
( for m in image joint; do
    [ -f runs/jangsu_ft/farm_${m}_preds.csv ] || $P training/train_jangsu_ft.py farm $m $1 > logs/jangsu_ft_farm_${m}.log 2>&1
  done ) &
( for m in image joint; do
    [ -f runs/jangsu_ft/random_${m}_preds.csv ] || $P training/train_jangsu_ft.py random $m $2 > logs/jangsu_ft_random_${m}.log 2>&1
  done ) &
wait
