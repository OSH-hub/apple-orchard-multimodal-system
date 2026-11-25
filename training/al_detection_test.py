"""액티브러닝(탐지)의 잠금 시험 평가. 설계는 docs/액티브러닝_설계.md 4절, 평가프로토콜 4-5절.

이미 학습해 둔 마지막 에폭 가중치(runs/al_detection/train/s{seed}_{회차}/weights/last.pt)를 ERWIAM 보조 분할의 시험 204장에서 평가한다.
새 학습은 없다. 한 번만 돈다.
 - 주 지표 mAP@0.5: 검증 때와 같은 ultralytics val 계산.
 - 정밀도·재현율·F1: 검증 분할에서 F1이 가장 큰 신뢰도를 정해 시험 분할에 그대로 쓴다.
 - 선정 방식 차이의 구간: 촬영 분 묶음 단위 재표집 2,000회(짝지음).
실행: CUDA_VISIBLE_DEVICES=<gpu> python al_detection_test.py <seed>
출력: ~/apple_p3/runs/locked_test/al_detection_s{seed}.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).parent))
import diagnose_yolo as D
import eval_ensemble as E

DS = "erwiam_within"
TAGS = ["r0", "uncertainty_r1", "uncertainty_r2", "random_r1", "random_r2", "random_r2_repeat"]
PAIRS = [("uncertainty_r1", "random_r1"), ("uncertainty_r2", "random_r2"), ("random_r2", "random_r2_repeat"),
         ("uncertainty_r2", "r0"), ("random_r2", "r0")]


def main():
    seed = int(sys.argv[1])
    out_file = D.ROOT / "runs" / "locked_test" / f"al_detection_s{seed}.json"
    if out_file.exists():
        sys.exit(f"{out_file} 가 이미 있다. 시험 평가는 한 번만 한다.")
    classes = list(range(4))
    D.IMGSZ = 1280
    val_imgs, test_imgs = D.load(DS, "val"), D.load(DS, "test")
    groups = E.image_groups(DS, test_imgs)
    rng = np.random.default_rng(E.BOOT_SEED)
    draws = [np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))]) for _ in range(E.BOOT)]
    ci = lambda v: [round(float(x), 3) for x in np.nanpercentile(v, [2.5, 97.5])]
    out = {"note": "locked test split (erwiam within-visit test); last-epoch weights of the AL runs; no new training; evaluated once",
           "seed": seed, "test_images": len(test_imgs), "test_groups": len(groups), "bootstrap_draws": E.BOOT, "models": {}}
    boots = {}
    for tag in TAGS:
        model = YOLO(str(D.ROOT / "runs" / "al_detection" / "train" / f"s{seed}_{tag}" / "weights" / "last.pt"))
        v = model.val(data=str(D.ROOT / "yolo" / DS / "data.yaml"), split="test", imgsz=1280, batch=8, device=0, plots=False,
                      project=str(D.ROOT / "runs" / "locked_test" / "al_detection_val"), name=f"s{seed}_{tag}", exist_ok=True)
        conf, val_op = D.operating_conf(D.predict(model, DS, "val", val_imgs, 0))
        test = D.predict(model, DS, "test", test_imgs, 0)
        rows = E.per_image(test, classes)
        boots[tag] = np.array([E.mean_ap(rows, d, classes) for d in draws])
        out["models"][tag] = {"map50": float(v.box.map50), "map50_95": float(v.box.map),
                              "map50_by_class": {v.names[c]: float(v.box.ap50[i]) for i, c in enumerate(v.box.ap_class_index)},
                              "map50_own_formula": round(E.mean_ap(rows, np.arange(len(test)), classes), 4),
                              "map50_own_formula_ci95_group": ci(boots[tag]),
                              "conf_fixed_from_val": round(conf, 4), "val_at_that_conf": {k: round(x, 4) for k, x in val_op.items()},
                              "test_at_that_conf": {k: round(x, 4) for k, x in E.at_conf(test, conf).items()}}
        print(seed, tag, out["models"][tag], flush=True)
    out["paired_difference_own_formula"] = {
        f"{a}_minus_{b}": {"difference": round(out["models"][a]["map50_own_formula"] - out["models"][b]["map50_own_formula"], 4),
                           "ci95_group": ci(boots[a] - boots[b])} for a, b in PAIRS}
    out_file.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
