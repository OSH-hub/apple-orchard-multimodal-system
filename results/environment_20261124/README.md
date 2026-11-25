# 실행 환경 기록 (2026-11-24 수집)

논문의 방법 절(소프트웨어 버전, 장비, 학습 설정)에 쓰는 원자료다. 서버에서 명령으로 뽑은 그대로이며 손으로 고치지 않았다.

| 파일 | 내용 |
|---|---|
| `system.txt` | 학습 서버의 운영체제, 커널, CPU, 메모리, GPU 기종·드라이버, Python·PyTorch·CUDA·cuDNN 버전 |
| `pip_freeze_detection.txt` | conda 환경 `detection`의 전체 패키지 버전 |
| `pip_freeze_ts.txt`, `python_ts.txt` | conda 환경 `ts`의 전체 패키지 버전과 Python 버전 |
| `pretrained_weights_sha256.txt` | COCO 사전학습 가중치 파일의 SHA-256 |
| `yolo_args/*.yaml` | 탐지 실험별 전체 학습 설정(ultralytics가 저장한 `args.yaml`). 시드 0 실험 16건과 시드 1·2 반복 실험 28건(2026-11-25 추가) |

## 요약

- 장비: AMD Ryzen Threadripper PRO 7955WX(16코어), 메모리 251 GB, NVIDIA GeForce RTX 5090 32 GB 3장, 드라이버 570.211.01
- 운영체제: Ubuntu 24.04.3 LTS, 커널 6.17.0
- `detection` 환경: Python 3.11.15, PyTorch 2.11.0(CUDA 12.8), torchvision 0.26.0, ultralytics 8.4.86, timm 1.0.27, OpenCV 5.0.0.93, NumPy 2.4.4
- `ts` 환경: scikit-learn 1.9.0, pandas 2.3.3, PyTorch 2.11.0
- 실험 실행은 대기열 스크립트(`training/run_*.sh`) 기준으로 `detection` 환경을 썼다. 스크립트별 실행 환경은 각 스크립트 첫머리의 실행 안내와 대기열 스크립트에 적혀 있다.
- 자료 수집·분할 생성·자료 감사는 로컬 PC(Windows 11, Python 3.11.9)에서 했다.

## 아직 없는 것

- 코드가 저장소로 관리되지 않아 실험별 코드 시점을 커밋으로 지정할 수 없다. 스크립트는 `training/`, `tools/`, `service/`에 현재 상태로 있다.
