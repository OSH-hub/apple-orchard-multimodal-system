#!/bin/bash
# 화면 확인용 서버: 재생 1회차의 기록을 복사해 띄운다. 사용: start_demo.sh <gpu> [포트]
cd ~/apple_p3
cp service_data/replay_1.sqlite service_data/demo.sqlite
# 재생 기록에는 적응 계열 r1·r2가 처리한 요청이 있다. 화면에 계열 전체가 보이도록 등록 폴더에 넣어 둔다.
for r in 1 2; do
  [ -d service_models/detect_fireblight_al_r$r ] || cp -r service_models_staging/detect_fireblight_al_r$r service_models/
done
setsid nohup ~/anaconda3/envs/detection/bin/python service/app.py --port ${2:-8765} --db service_data/demo.sqlite \
  --images service_data/images_replay_1 --device $1 > logs/service_demo.log 2>&1 < /dev/null &
