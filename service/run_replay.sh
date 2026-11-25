#!/bin/bash
# 재생 시나리오를 새 서버·새 DB에서 두 번 돌리고(S1~S7, S9) 두 번의 출력이 같은지 비교한 뒤(S8) 부하 시험(S10)을 한다.
# GPU 한 장을 서비스가 혼자 쓰는 상태에서 실행한다.
# 사용: run_replay.sh <gpu 번호> [포트]
cd ~/apple_p3
GPU=$1; PORT=${2:-8766}
PY=~/anaconda3/envs/detection/bin/python
start() {  # $1 = DB 이름
  # 적응 계열 r1·r2는 S9가 대기 폴더에서 옮겨 등록한다. 서버를 띄우기 전에는 등록 폴더에 없어야 한다.
  rm -rf service_models/detect_fireblight_al_r1 service_models/detect_fireblight_al_r2
  rm -rf service_data/$1.sqlite service_data/images_$1
  mkdir -p service_data/images_$1
  $PY service/app.py --port $PORT --db service_data/$1.sqlite --images service_data/images_$1 --device $GPU > logs/service_$1.log 2>&1 &
  PID=$!
  for n in $(seq 1 180); do curl -s localhost:$PORT/v1/health > /dev/null && break; sleep 1; done
}
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader > service_data/replay_gpu_state.txt
for i in 1 2; do
  start replay_$i
  $PY service/replay.py --base http://127.0.0.1:$PORT --out service_data/replay_$i.json
  kill $PID; wait $PID 2>/dev/null
done
$PY service/replay.py --compare service_data/replay_1.json service_data/replay_2.json
start consistency  # 서비스 출력과 평가 코드 출력의 일치 확인
CUDA_VISIBLE_DEVICES=$GPU $PY service/check_consistency.py 0 --base http://127.0.0.1:$PORT --out service_data/consistency.json > logs/service_consistency_check.log 2>&1
kill $PID; wait $PID 2>/dev/null
start loadtest
$PY service/loadtest.py --base http://127.0.0.1:$PORT --out service_data/loadtest.json --gpu-state "$(tr '\n' ';' < service_data/replay_gpu_state.txt)"
kill $PID; wait $PID 2>/dev/null
rm -rf service_data/images_loadtest  # 부하 시험이 올린 영상 사본(검증 분할 영상의 복사본)
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader >> service_data/replay_gpu_state.txt
echo done > logs/service_replay.done
