"""오프라인 액티브러닝(탐지): ERWIAM 보조 분할. 설계는 docs/액티브러닝_설계.md 4절.

서버 detection 환경에서 실행한다. ~/apple_p3/yolo/erwiam_within (prep_yolo.py 산출물)을 쓴다.
실행: python al_detection.py <gpu 번호> <seed>
출력: ~/apple_p3/runs/al_detection/s{seed}.json
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from ultralytics import YOLO

ROOT = Path.home() / "apple_p3"
DS = ROOT / "yolo" / "erwiam_within"
OUT = ROOT / "runs" / "al_detection"
SPLIT_SEED = "P3-split-lock-20261123"
CFG = {"weights": "yolov8m.pt", "imgsz": 1280, "epochs": 60, "batch": 8, "workers": 8,
       "init_fraction": 0.20, "round_fraction": 0.15, "rounds": 2, "predict_conf": 0.1}
NAMES = ["FLOWER", "SHOOT_", "MAYBE_", "LEAF__"]


def workdir(seed):
    """시드별 작업 폴더. 영상 링크와 라벨 사본을 따로 두어 라벨 캐시가 다른 실행과 섞이지 않게 한다."""
    work = OUT / f"s{seed}"
    for part in ("train", "val"):
        (work / "images" / part).mkdir(parents=True, exist_ok=True)
        (work / "labels" / part).mkdir(parents=True, exist_ok=True)
        for p in sorted((DS / "images" / part).iterdir()):
            a = work / "images" / part / p.name
            if not a.exists():
                a.symlink_to(p.resolve())
            b = work / "labels" / part / (p.stem + ".txt")
            if not b.exists():
                b.write_text((DS / "labels" / part / b.name).read_text(encoding="utf-8"), encoding="utf-8")
    return work


def fit(images, tag, seed, gpu, train_seed=None):
    """images 목록으로 학습하고 마지막 에폭 가중치로 검증 분할을 평가한다."""
    work = OUT / f"s{seed}"
    lst = work / f"{tag}_train.txt"
    lst.write_text("\n".join(str(p) for p in images) + "\n", encoding="utf-8")
    yaml = work / f"{tag}.yaml"
    yaml.write_text("\n".join([f"path: {work}", f"train: {lst}", "val: images/val", "names:"]
                              + [f"  {i}: {n}" for i, n in enumerate(NAMES)]) + "\n", encoding="utf-8")
    run = f"s{seed}_{tag}"
    t0 = time.time()
    last = OUT / "train" / run / "weights" / "last.pt"
    csv = OUT / "train" / run / "results.csv"
    # 같은 영상 목록·같은 난수로 60에폭을 이미 마친 학습은 다시 하지 않는다(중단 후 재시작용)
    reused = last.exists() and csv.exists() and len(csv.read_text().strip().splitlines()) == CFG["epochs"] + 1
    if not reused:
        model = YOLO(str(ROOT / "weights" / CFG["weights"]))
        model.train(data=str(yaml), imgsz=CFG["imgsz"], epochs=CFG["epochs"], patience=CFG["epochs"], batch=CFG["batch"],
                    workers=CFG["workers"], device=gpu, seed=seed if train_seed is None else train_seed, deterministic=True,
                    project=str(OUT / "train"), name=run, exist_ok=True, plots=False)
        last = Path(model.trainer.last)
    m = YOLO(str(last))
    # save_json: 검증 표본별 예측을 남겨 나중에 묶음 단위 재표집과 고정 신뢰도 F1을 계산한다
    v = m.val(data=str(yaml), split="val", imgsz=CFG["imgsz"], batch=CFG["batch"], device=gpu, plots=False, save_json=True,
              project=str(OUT / "val"), name=run, exist_ok=True)
    p, r = float(v.box.mp), float(v.box.mr)
    return m, {"map50": float(v.box.map50), "map50_95": float(v.box.map), "precision_at_max_f1": p, "recall_at_max_f1": r,
               "f1_at_max_f1": 2 * p * r / max(p + r, 1e-9),
               "map50_by_class": {v.names[c]: float(v.box.ap50[i]) for i, c in enumerate(v.box.ap_class_index)},
               "train_seconds": time.time() - t0, "training_reused_after_restart": reused}


def uncertainty(model, images, gpu):
    out = {}
    # 경로 목록을 넘기면 결과에 파일명이 남지 않는다(image0.jpg). 영상과 결과의 짝이 어긋나지 않도록 한 장씩 예측한다.
    for p in images:
        res = model.predict(str(p), imgsz=CFG["imgsz"], conf=CFG["predict_conf"], device=gpu, verbose=False)
        assert len(res) == 1 and Path(res[0].path).name == p.name, (p, res[0].path)
        conf = res[0].boxes.conf.cpu().numpy()
        out[p] = float(np.mean(1 - conf)) if len(conf) else 1.0
    assert len(out) == len(images)
    return out


def boxes(images):
    counts = np.zeros(4, dtype=int)
    for p in images:
        for line in (DS / "labels" / "train" / (p.stem + ".txt")).read_text().splitlines():
            counts[int(line.split()[0])] += 1
    return dict(zip(NAMES, map(int, counts)))


def visits(images):
    """파일명 앞 8자리(촬영일)별 영상 수."""
    out = {}
    for p in images:
        out[p.name[:8]] = out.get(p.name[:8], 0) + 1
    return dict(sorted(out.items()))


def main() -> int:
    gpu, seed = int(sys.argv[1]), int(sys.argv[2])
    OUT.mkdir(parents=True, exist_ok=True)
    pool = sorted((workdir(seed) / "images" / "train").iterdir())
    hashed = sorted(pool, key=lambda p: hashlib.sha256(f"{SPLIT_SEED}|{seed}|{p.stem}".encode()).hexdigest())
    rank = {p: i for i, p in enumerate(hashed)}
    n0, budget = round(CFG["init_fraction"] * len(pool)), round(CFG["round_fraction"] * len(pool))
    l0 = hashed[:n0]
    t0 = time.time()
    model0, s0 = fit(l0, "r0", seed, gpu)
    base = {"round": 0, "labelled_images": len(l0), "labelled_boxes": boxes(l0), "labelled_by_visit": visits(l0), **s0}
    print("seed", seed, base, flush=True)
    result = {"seed": seed, "config": CFG, "pool_images": len(pool), "arms": {}}
    for arm in ("uncertainty", "random"):
        labelled, model, hist = list(l0), model0, [base]
        for rnd in (1, 2):
            done = set(labelled)
            rest = [p for p in hashed if p not in done]
            if arm == "uncertainty":
                u = uncertainty(model, rest, gpu)
                order = sorted(rest, key=lambda p: (-u[p], rank[p]))  # 동점은 해시 순서
            else:
                order = rest  # 해시 순서
            new = order[:budget]
            labelled += new
            model, s = fit(labelled, f"{arm}_r{rnd}", seed, gpu)
            h = {"round": rnd, "labelled_images": len(labelled), "labelled_boxes": boxes(labelled), "acquired_images": len(new),
                 "acquired_boxes": boxes(new), "acquired_by_visit": visits(new), "acquired": [p.name for p in new], **s}
            if arm == "uncertainty":
                h["acquired_mean_uncertainty"] = float(np.mean([u[p] for p in new]))
                h["acquired_without_detection"] = int(sum(u[p] == 1.0 for p in new))
            print("seed", seed, arm, {k: v for k, v in h.items() if k != "acquired"}, flush=True)
            hist.append(h)
        result["arms"][arm] = hist
        if arm == "random":
            # 잡음 바닥: 무작위 2회차와 같은 라벨 집합을 학습 난수만 바꿔 한 번 더 학습한다
            _, rep = fit(labelled, "random_r2_repeat", seed, gpu, train_seed=seed + 100)
            result["noise_floor_repeat_of_random_r2"] = rep
            print("seed", seed, "repeat", rep, flush=True)
    result["seconds"] = time.time() - t0
    (OUT / f"s{seed}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
