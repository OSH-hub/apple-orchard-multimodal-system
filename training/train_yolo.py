"""YOLO 기준 모델 학습. 서버에서 실행한다.

설정은 학습 전에 고정했다(아래 CONFIG). 가중치 선택은 검증 분할만 쓴다.
시험 분할은 이 스크립트에서 평가하지 않는다.

실행: python train_yolo.py <optima|erwiam_primary|erwiam_within> <gpu 번호> [seed] [tag] [설정 JSON]
  tag와 설정 JSON을 주면 기준 설정(CONFIG)의 일부를 바꾼 개선 실험으로 돈다. 예:
  python train_yolo.py optima 1 0 x '{"weights": "yolov8x.pt"}'
  개선 실험도 검증 분할로만 고른다.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from ultralytics import RTDETR
from ultralytics import YOLO as _YOLO

ROOT = Path.home() / "apple_p3"


def YOLO(path):
    """가중치 이름이 rtdetr 로 시작하면 RT-DETR 로 읽는다(비교 실험, 평가프로토콜 4-6절). 학습된 실행 폴더의 가중치는 실행 이름으로 가린다."""
    p = Path(path)
    return RTDETR(str(p)) if p.name.startswith("rtdetr") or "_rtdetr_" in p.parent.parent.name else _YOLO(str(p))
CONFIG = {
    "weights": "yolov8m.pt",   # COCO 사전학습 가중치
    "imgsz": 1280,             # ERWIAM 1280x1280, OPTIMA 1600x1200
    "epochs": 100,
    "patience": 30,            # 검증 지표가 30 에폭 동안 나아지지 않으면 멈춤
    "batch": 8,
    "workers": 8,
    "optimizer": "auto",
    "deterministic": True,
}


def main() -> int:
    name, device = sys.argv[1], int(sys.argv[2])
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    tag = sys.argv[4] if len(sys.argv) > 4 else "baseline"
    conf = {**CONFIG, **(json.loads(sys.argv[5]) if len(sys.argv) > 5 else {})}
    run = f"{name}_{tag}_s{seed}"
    cfg = {k: v for k, v in conf.items() if k != "weights"}
    model = YOLO(str(ROOT / "weights" / conf["weights"]))
    model.train(data=str(ROOT / "yolo" / name / "data.yaml"), device=device, seed=seed,
                project=str(ROOT / "runs"), name=run, exist_ok=False, **cfg)
    out = ROOT / "runs" / run
    val = YOLO(str(out / "weights" / "best.pt")).val(
        data=str(ROOT / "yolo" / name / "data.yaml"), split="val", imgsz=conf["imgsz"],
        batch=conf["batch"], device=device, project=str(ROOT / "runs"), name=run + "_val", plots=True)
    summary = {
        "run": run, "dataset": name, "seed": seed, "tag": tag, "config": conf, "split_evaluated": "val",
        "map50": float(val.box.map50), "map50_95": float(val.box.map),
        "precision": float(val.box.mp), "recall": float(val.box.mr),
        "per_class": {val.names[c]: {"map50": float(val.box.ap50[i]), "precision": float(val.box.p[i]),
                                     "recall": float(val.box.r[i])} for i, c in enumerate(val.box.ap_class_index)},
    }
    (out / "val_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
