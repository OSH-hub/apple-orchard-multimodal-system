"""서비스의 탐지 출력이 평가 코드의 출력과 같은지 확인한다. 서버 detection 환경에서, 서비스가 떠 있는 상태로 실행한다.

 1. 묶음: 검증 영상 N장을 서비스(detect_scab_ens5)에 보낸 결과와 training/eval_ensemble.py 방식(경로로 예측 → fuse)의 결과 비교
 2. 불확실성: 후보 영상 N장을 서비스(detect_fireblight_al_r0)에 보낸 불확실성과 training/al_detection.py 방식의 값 비교
검증 분할과 학습 분할의 영상만 쓴다.

실행: python service/check_consistency.py <gpu 번호> --base http://127.0.0.1:8767 --out ~/apple_p3/service_data/consistency.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from ultralytics import YOLO

ROOT = Path.home() / "apple_p3"
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_ensemble as E
import replay as R

N = 30


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("gpu", type=int)
    ap.add_argument("--base", default="http://127.0.0.1:8767")
    ap.add_argument("--out", default=str(ROOT / "service_data" / "consistency.json"))
    a = ap.parse_args()
    c = R.Client(a.base)
    out = {}

    # 1. 묶음
    c.post("/v1/models/activate", {"task": "scab", "version": "detect_scab_ens5"})
    meta = json.loads((ROOT / "service_models" / "detect_scab_ens5" / "meta.json").read_text(encoding="utf-8"))
    members = [(YOLO(str(ROOT / "service_models" / "detect_scab_ens5" / m["file"])), m["imgsz"]) for m in meta["members"]]
    imgs = sorted((ROOT / "yolo" / "optima" / "images" / "val").iterdir())[:N]
    n_diff, score_diff, box_diff, n_boxes = 0, 0.0, 0.0, 0
    for i, p in enumerate(imgs):
        per = [m.predict(str(p), imgsz=s, conf=0.001, device=a.gpu, verbose=False)[0].boxes for m, s in members]
        b = np.concatenate([x.xyxy.cpu().numpy().astype(float) for x in per])
        s = np.concatenate([x.conf.cpu().numpy().astype(float) for x in per])
        fb, fs = E.fuse(b, s, len(members)) if len(s) else (np.zeros((0, 4)), np.zeros(0))
        keep = np.argsort(-fs)[: int((fs >= 0.1).sum())]
        r = c.post("/v1/detect", {"request_id": f"cons-ens-{i}", "source_id": "cons", "sample_id": p.name, "observed_at": "2021-06-01T10:00:00",
                                  "task": "scab", "image_ref": f"yolo/optima/images/val/{p.name}"})[1]
        assert r["status"] == "ok", r
        got_s = np.array([x["confidence"] for x in r["boxes"]])
        got_b = np.array([x["xyxy"] for x in r["boxes"]]).reshape(-1, 4)
        n_boxes += len(keep)
        if len(got_s) != len(keep):
            n_diff += 1
            continue
        if len(keep):
            score_diff = max(score_diff, float(np.abs(got_s - fs[keep]).max()))
            box_diff = max(box_diff, float(np.abs(got_b - fb[keep]).max()))
    out["ensemble_vs_evaluation_code"] = {"images": len(imgs), "boxes_at_conf_0.1": n_boxes, "images_with_different_box_count": n_diff,
                                          "max_abs_score_diff": score_diff, "max_abs_box_coordinate_diff_px": box_diff}

    # 2. 불확실성
    c.post("/v1/models/activate", {"task": "fireblight", "version": "detect_fireblight_al_r0"})
    model = YOLO(str(ROOT / "service_models" / "detect_fireblight_al_r0" / "weights.pt"))
    initial = {Path(x).name for x in (ROOT / "runs" / "al_detection" / "s0" / "r0_train.txt").read_text().split()}
    pool = [p for p in sorted((ROOT / "yolo" / "erwiam_within" / "images" / "train").iterdir()) if p.name not in initial]
    rotated = [p for p in pool if Image.open(p).getexif().get(0x0112, 1) != 1]
    pick = rotated[: N // 2] + [p for p in pool if p not in rotated][: N - min(len(rotated), N // 2)]
    d = []
    for i, p in enumerate(pick):
        conf = model.predict(str(p), imgsz=1280, conf=0.1, device=a.gpu, verbose=False)[0].boxes.conf.cpu().numpy()
        want = float(np.mean(1 - conf)) if len(conf) else 1.0
        r = c.post("/v1/detect", {"request_id": f"cons-unc-{i}", "source_id": "cons", "sample_id": p.name, "observed_at": "2021-06-01T10:00:00",
                                  "task": "fireblight", "image_ref": f"yolo/erwiam_within/images/train/{p.name}"})[1]
        d.append(abs(r["uncertainty"] - want))
    out["uncertainty_vs_experiment_code"] = {"images": len(pick), "pool_images_with_exif_rotation": len(rotated),
                                             "rotated_images_checked": min(len(rotated), N // 2), "max_abs_diff": max(d),
                                             "images_with_diff_above_0.01": int(sum(x > 0.01 for x in d))}
    c.post("/v1/models/activate", {"task": "fireblight", "version": "detect_fireblight_v2"})
    out["pass"] = bool(n_diff == 0 and score_diff < 0.01 and box_diff < 2.0 and max(d) < 0.01)
    Path(a.out).expanduser().write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
