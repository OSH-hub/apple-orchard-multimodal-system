"""서비스용 탐지 모델을 내보낸다. 서버 detection 환경에서 실행한다.

검증 분할에서 F1이 최대가 되는 신뢰도를 구해 경보 임계값으로 모델과 함께 저장한다. 시험 분할은 쓰지 않는다.

실행: python service/export_detectors.py <gpu 번호>
출력: ~/apple_p3/service_models/detect_{task}_{version}/weights.pt, meta.json
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from ultralytics import YOLO

ROOT = Path.home() / "apple_p3"
OUT = ROOT / "service_models"
# (과제, 버전, 학습 실행, 자료 폴더, 설명)
MODELS = [
    ("scab", "v1", "optima_baseline_s0", "optima", "yolov8m 기준 설정"),
    ("scab", "v2", "optima_aug_s0", "optima", "yolov8m 강한 증강(검증 mAP가 더 높음)"),
    ("fireblight", "v1", "erwiam_within_baseline_s0", "erwiam_within", "yolov8m 기준 설정, 보조 분할"),
]


def main() -> int:
    gpu = int(sys.argv[1])
    for task, version, run, ds, note in MODELS:
        out = OUT / f"detect_{task}_{version}"
        out.mkdir(parents=True, exist_ok=True)
        src = ROOT / "runs" / run / "weights" / "best.pt"
        shutil.copy2(src, out / "weights.pt")
        cfg = json.loads((ROOT / "runs" / run / "val_summary.json").read_text(encoding="utf-8"))["config"]
        v = YOLO(str(out / "weights.pt")).val(data=str(ROOT / "yolo" / ds / "data.yaml"), split="val", imgsz=cfg["imgsz"],
                                              batch=cfg["batch"], device=gpu, plots=False,
                                              project=str(ROOT / "runs" / "service_export"), name=f"{task}_{version}", exist_ok=True)
        f1 = np.asarray(v.box.f1_curve)  # 클래스 x 신뢰도 격자
        px = np.asarray(v.box.px)
        conf = float(px[f1.mean(0).argmax()])
        meta = {"task": task, "version": f"detect_{task}_{version}", "note": note, "source_run": run, "imgsz": cfg["imgsz"],
                "names": {int(k): n for k, n in v.names.items()}, "alert_conf": conf,
                "alert_conf_rule": "검증 분할에서 클래스 평균 F1이 최대가 되는 신뢰도",
                "val": {"map50": float(v.box.map50), "precision": float(v.box.mp), "recall": float(v.box.mr)},
                "trained_on": f"{ds} 학습 분할", "validated_on": f"{ds} 검증 분할",
                "weights_sha256": hashlib.sha256((out / "weights.pt").read_bytes()).hexdigest()}
        (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        print(meta["version"], "alert_conf", round(conf, 3), meta["val"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
