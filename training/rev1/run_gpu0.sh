#!/bin/bash
cd ~/apple_p3
PY=~/anaconda3/envs/detection/bin/python
mkdir -p logs/rev1
for s in 0 1 2; do for b in resnet50 efficientnetv2_s mobilenetv3_large convnext_tiny vit_b16; do
  [ -f runs/rev1_leaf_backbones/${b}_s${s}.json ] || $PY training/rev1/leaf_backbones.py 0 $b $s >> logs/rev1/leaf_backbones.log 2>&1
done; done
for s in 0 1 2 3 4 5 6 7 8 9; do for t in main low; do
  [ -f runs/rev1_al_classification/${t}_s${s}.json ] || $PY training/rev1/al_classification_strategies.py 0 $s $t >> logs/rev1/al_cls.log 2>&1
done; done
echo done > logs/rev1/gpu0.done
