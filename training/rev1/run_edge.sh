#!/bin/bash
cd ~/apple_p3
PY=~/anaconda3/envs/detection/bin/python
mkdir -p service_data/rev1_edge runs/rev1_edge
rm -f service_data/rev1_edge/edge.sqlite
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=""
taskset -c 0-3 $PY service/app.py --port 8790 --db service_data/rev1_edge/edge.sqlite --images service_data/rev1_edge/images --device cpu > logs/rev1/edge_server.log 2>&1 &
SRV=$!
for i in $(seq 1 60); do curl -s http://127.0.0.1:8790/v1/health > /dev/null && break; sleep 5; done
cd service
taskset -c 4-7 $PY -c "
import sys; sys.argv=['loadtest.py','--base','http://127.0.0.1:8790','--out','$HOME/apple_p3/runs/rev1_edge/loadtest_cpu4.json','--gpu-state','none (CPU only, 4 cores, 4 threads)']
import loadtest as L
L.LEVELS=(1,)
L.COUNTS={k: 20 for k in L.COUNTS}
L.MIXED, L.MIXED_LEVEL = 24, 1
sys.exit(L.main())
" > ../logs/rev1/edge_client.log 2>&1
kill $SRV
echo done > ../logs/rev1/edge.done
