#!/bin/bash
cd ~/apple_p3
for d in optima erwiam_within erwiam_primary; do [ -f runs/rev1_fusion_controls/$d.json ] || ~/anaconda3/envs/detection/bin/python training/rev1/fusion_controls.py $d 0 > logs/rev1/fusion_controls_$d.log 2>&1; done
