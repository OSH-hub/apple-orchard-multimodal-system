#!/bin/bash
cd ~/apple_p3
cp service_data/replay_1.sqlite service_data/demo.sqlite
for r in 1 2; do
  [ -d service_models/detect_fireblight_al_r$r ] || cp -r service_models_staging/detect_fireblight_al_r$r service_models/
done
setsid nohup ~/anaconda3/envs/detection/bin/python service/app.py --port ${2:-8765} --db service_data/demo.sqlite \
  --images service_data/images_replay_1 --device $1 > logs/service_demo.log 2>&1 < /dev/null &
