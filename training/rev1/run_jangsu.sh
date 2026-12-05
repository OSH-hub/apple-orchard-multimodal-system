#!/bin/bash
cd ~/apple_p3
for b in resnet50 efficientnetv2_s mobilenetv3_large convnext_tiny vit_b16; do
  [ -f fusion/rev1/jangsu_emb_$b.npy ] || ~/anaconda3/envs/detection/bin/python training/rev1/jangsu_backbones_extract.py 0 $b >> logs/rev1/jangsu.log 2>&1
done
cd training && ~/anaconda3/envs/ts/bin/python rev1/jangsu_backbones_eval.py >> ../logs/rev1/jangsu.log 2>&1
