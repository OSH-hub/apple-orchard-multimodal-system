#!/bin/bash
cd ~/apple_p3
for s in 0 1 2 3 4 5 6 7 8 9; do
  [ -f runs/rev1_al_domain/s$s.json ] || ~/anaconda3/envs/detection/bin/python training/rev1/al_domain_shift.py $1 $s >> logs/rev1/al_domain.log 2>&1
done
