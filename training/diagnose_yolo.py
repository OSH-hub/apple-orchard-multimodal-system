"""탐지 기준 모델의 오류 진단(검증 분할과 학습 분할 표본만 사용, 시험 분할은 읽지 않는다).

서버 detection 환경에서 실행한다: python diagnose_yolo.py <gpu 번호>
출력: ~/apple_p3/runs/diagnosis/yolo_diagnosis.json, runs/diagnosis/sheets/*.jpg

보는 것
 1. 학습 분할 표본과 검증 분할의 mAP 차이(과적합인지, 학습 자료에서도 못 맞히는지)
 2. IoU 기준 0.5/0.3/0.1, 클래스 무시 mAP(위치 문제인지 클래스 문제인지)
 3. 놓친 정답과 틀린 예측의 유형 분류
 4. 정답 상자 크기별 재현율
 5. 클래스 혼동표
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path.home() / "apple_p3"
OUT = ROOT / "runs" / "diagnosis"
IMGSZ = 1280
RUNS = {"optima": "optima_baseline_s0", "erwiam_primary": "erwiam_primary_baseline_s0",
        "erwiam_within": "erwiam_within_baseline_s0"}
NAMES = {"optima": ["apple_scab"], "erwiam_primary": ["FLOWER", "SHOOT_", "MAYBE_", "LEAF__"],
         "erwiam_within": ["FLOWER", "SHOOT_", "MAYBE_", "LEAF__"]}
BINS = [0, 16, 32, 64, 128, 1e9]  # 1280 입력 기준 상자 한 변(넓이 제곱근) 화소


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


def load(ds, part, limit=None):
    imgs = sorted((ROOT / "yolo" / ds / "images" / part).iterdir())
    if limit and len(imgs) > limit:
        imgs = sorted(imgs, key=lambda p: hashlib.sha256(p.name.encode()).hexdigest())[:limit]
    return imgs


def predict(model, ds, part, imgs, gpu):
    recs = []
    for p in imgs:
        r = model.predict(str(p), imgsz=IMGSZ, conf=0.001, device=gpu, verbose=False)[0]
        h, w = r.orig_shape
        gt = []
        for line in (ROOT / "yolo" / ds / "labels" / part / (p.stem + ".txt")).read_text().splitlines():
            c, x, y, bw, bh = line.split()[:5]
            x, y, bw, bh = float(x) * w, float(y) * h, float(bw) * w, float(bh) * h
            gt.append([x - bw / 2, y - bh / 2, x + bw / 2, y + bh / 2, int(c)])
        gt = np.array(gt, dtype=float).reshape(-1, 5)
        recs.append({"path": p, "scale": IMGSZ / max(h, w), "gt": gt[:, :4], "gc": gt[:, 4].astype(int),
                     "pb": r.boxes.xyxy.cpu().numpy().astype(float), "pc": r.boxes.cls.cpu().numpy().astype(int),
                     "ps": r.boxes.conf.cpu().numpy().astype(float)})
    return recs


def match(rec, thr, agnostic=False, min_conf=0.0):
    """신뢰도 순으로 예측을 정답에 하나씩 붙인다. 반환: 예측별 붙은 정답 번호(-1은 없음)."""
    keep = np.where(rec["ps"] >= min_conf)[0]
    order = keep[np.argsort(-rec["ps"][keep])]
    ious = iou_matrix(rec["pb"], rec["gt"])
    used = np.zeros(len(rec["gt"]), dtype=bool)
    assign = -np.ones(len(rec["pb"]), dtype=int)
    for i in order:
        ok = ~used & (ious[i] >= thr) if len(used) else used
        if not agnostic and len(used):
            ok &= rec["gc"] == rec["pc"][i]
        if ok.any():
            j = int(np.argmax(np.where(ok, ious[i], -1)))
            used[j] = True
            assign[i] = j
    return assign


def average_precision(recs, thr, classes, agnostic=False, drop=()):
    """클래스별 AP(101점 보간). drop에 든 클래스는 정답과 예측에서 모두 뺀다."""
    aps = {}
    groups = [None] if agnostic else [c for c in classes if c not in drop]
    for c in groups:
        tp, sc, n_gt = [], [], 0
        for rec in recs:
            if c is None:
                gm, pm = ~np.isin(rec["gc"], drop), ~np.isin(rec["pc"], drop)
            else:
                gm, pm = rec["gc"] == c, rec["pc"] == c
            sub = {"gt": rec["gt"][gm], "gc": rec["gc"][gm], "pb": rec["pb"][pm], "pc": rec["pc"][pm], "ps": rec["ps"][pm]}
            a = match(sub, thr, agnostic=True)
            tp += list(a >= 0); sc += list(sub["ps"]); n_gt += int(gm.sum())
        if n_gt == 0:
            continue
        o = np.argsort(-np.array(sc))
        t = np.array(tp, dtype=float)[o]
        rc = np.concatenate([[0], np.cumsum(t) / n_gt, [1]])
        pr = np.concatenate([[1], np.cumsum(t) / (np.arange(len(t)) + 1), [0]]) if len(t) else np.array([1, 0.0])
        if len(t) == 0:
            rc = np.array([0, 1.0])
        pr = np.flip(np.maximum.accumulate(np.flip(pr)))
        x = np.linspace(0, 1, 101)
        aps["all" if c is None else c] = float(np.mean(np.interp(x, rc, pr)))
    return aps


def operating_conf(recs):
    """전체 상자 기준 F1이 가장 큰 신뢰도."""
    tp, sc, n = [], [], 0
    for rec in recs:
        a = match(rec, 0.5)
        tp += list(a >= 0); sc += list(rec["ps"]); n += len(rec["gt"])
    o = np.argsort(-np.array(sc))
    t = np.cumsum(np.array(tp, dtype=float)[o])
    p, r = t / (np.arange(len(t)) + 1), t / max(n, 1)
    f = 2 * p * r / np.maximum(p + r, 1e-9)
    k = int(np.argmax(f))
    return float(np.array(sc)[o][k]), {"precision": float(p[k]), "recall": float(r[k]), "f1": float(f[k])}


def errors(recs, conf, names):
    nc = len(names)
    miss = {"matched": 0, "found_but_low_confidence": 0, "wrong_class": 0, "partial_overlap": 0, "nothing_near": 0}
    fp = {"matched": 0, "wrong_class": 0, "duplicate": 0, "partial_overlap": 0, "background": 0}
    conf_mat = np.zeros((nc, nc + 1), dtype=int)  # 행=정답, 열=가장 많이 겹친 예측의 클래스, 마지막 열=없음
    size = {"n": np.zeros(len(BINS) - 1, int), "hit": np.zeros(len(BINS) - 1, int), "ceiling": np.zeros(len(BINS) - 1, int)}
    by_class_miss = {n: dict.fromkeys(miss, 0) for n in names}
    for rec in recs:
        a = match(rec, 0.5, min_conf=conf)
        a_all = match(rec, 0.5)
        hot = rec["ps"] >= conf
        ious = iou_matrix(rec["gt"], rec["pb"])
        got, got_all = set(a[a >= 0]), set(a_all[a_all >= 0])
        side = np.sqrt((rec["gt"][:, 2] - rec["gt"][:, 0]) * (rec["gt"][:, 3] - rec["gt"][:, 1])) * rec["scale"]
        for j in range(len(rec["gt"])):
            b = int(np.digitize(side[j], BINS) - 1)
            size["n"][b] += 1; size["hit"][b] += j in got; size["ceiling"][b] += j in got_all
            c = rec["gc"][j]
            row = ious[j] if ious.shape[1] else np.zeros(0)
            hi = row * hot if len(row) else row
            if j in got:
                kind = "matched"
            elif len(row) and ((row >= 0.5) & (rec["pc"] == c) & ~hot).any():
                kind = "found_but_low_confidence"
            elif len(row) and ((hi >= 0.5) & (rec["pc"] != c)).any():
                kind = "wrong_class"
            elif len(row) and (hi >= 0.1).any():
                kind = "partial_overlap"
            else:
                kind = "nothing_near"
            miss[kind] += 1; by_class_miss[names[c]][kind] += 1
            if len(row) and (hi >= 0.5).any():
                conf_mat[c, rec["pc"][int(np.argmax(np.where(hi >= 0.5, hi, -1)))]] += 1
            else:
                conf_mat[c, nc] += 1
        for i in np.where(hot)[0]:
            col = ious[:, i] if ious.shape[0] else np.zeros(0)
            if a[i] >= 0:
                fp["matched"] += 1
            elif len(col) and ((col >= 0.5) & (rec["gc"] != rec["pc"][i])).any():
                fp["wrong_class"] += 1
            elif len(col) and (col >= 0.5).any():
                fp["duplicate"] += 1
            elif len(col) and (col >= 0.1).any():
                fp["partial_overlap"] += 1
            else:
                fp["background"] += 1
    labels = [f"<{BINS[i + 1]:g}px" if i == 0 else (f">={BINS[i]:g}px" if i == len(BINS) - 2 else f"{BINS[i]:g}-{BINS[i + 1]:g}px")
              for i in range(len(BINS) - 1)]
    return {"ground_truth_outcome": miss, "ground_truth_outcome_by_class": by_class_miss, "prediction_outcome": fp,
            "confusion_rows_truth_cols_pred_last_none": {names[c]: conf_mat[c].tolist() for c in range(nc)},
            "recall_by_box_side_at_1280": {labels[i]: {"boxes": int(size["n"][i]),
                                                       "recall_at_operating_conf": round(size["hit"][i] / max(size["n"][i], 1), 3),
                                                       "recall_ceiling_conf_0.001": round(size["ceiling"][i] / max(size["n"][i], 1), 3)}
                                           for i in range(len(labels))}}


def sheets(ds, recs, conf, names):
    """정답(초록)과 예측(빨강: 기준 신뢰도 이상)을 그려 눈으로 볼 영상 몇 장을 남긴다. 정답 수가 많은 순으로 고른다."""
    d = OUT / "sheets"
    d.mkdir(parents=True, exist_ok=True)
    pick = sorted(recs, key=lambda r: (-len(r["gt"]), r["path"].name))[:2] + sorted(recs, key=lambda r: r["path"].name)[:2]
    for k, rec in enumerate(pick):
        im = cv2.imread(str(rec["path"]))
        t = max(2, int(round(max(im.shape[:2]) / 700)))
        for b, c in zip(rec["gt"], rec["gc"]):
            cv2.rectangle(im, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 220, 0), t)
            cv2.putText(im, names[c][:2], (int(b[0]), int(b[3]) + 12 * t), cv2.FONT_HERSHEY_SIMPLEX, 0.4 * t, (0, 220, 0), t)
        for b, c, s in zip(rec["pb"], rec["pc"], rec["ps"]):
            if s >= conf:
                cv2.rectangle(im, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 0, 255), t)
                cv2.putText(im, f"{names[c][:2]}{s:.2f}", (int(b[0]), max(12, int(b[1]) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4 * t, (0, 0, 255), t)
        s = 1600 / max(im.shape[:2])
        cv2.imwrite(str(d / f"{ds}_{k}.jpg"), cv2.resize(im, None, fx=s, fy=s), [cv2.IMWRITE_JPEG_QUALITY, 80])


def label_stats(ds, part, names):
    n_img, empty, counts, sides = 0, 0, np.zeros(len(names), int), []
    for p in (ROOT / "yolo" / ds / "labels" / part).iterdir():
        lines = p.read_text().splitlines()
        n_img += 1; empty += not lines
        for line in lines:
            c, _, _, w, h = line.split()[:5]
            counts[int(c)] += 1; sides.append((float(w) * float(h)) ** 0.5)
    q = np.quantile(sides, [0.1, 0.5, 0.9]) if sides else [0, 0, 0]
    return {"images": n_img, "images_without_boxes": int(empty), "boxes": dict(zip(names, map(int, counts))),
            "relative_box_side_q10_q50_q90": [round(float(v), 4) for v in q]}


def main() -> int:
    gpu = int(sys.argv[1])
    OUT.mkdir(parents=True, exist_ok=True)
    out = {"note": "validation split and a training-split sample only; test split not read", "imgsz": IMGSZ}
    for ds, run in RUNS.items():
        names = NAMES[ds]
        model = YOLO(str(ROOT / "runs" / run / "weights" / "best.pt"))
        val = predict(model, ds, "val", load(ds, "val"), gpu)
        trn = predict(model, ds, "train", load(ds, "train", 150), gpu)
        cls = list(range(len(names)))
        named = lambda d: {("all" if k == "all" else names[k]): round(v, 3) for k, v in d.items()}
        mean = lambda d: round(float(np.mean(list(d.values()))), 3)
        conf, op = operating_conf(val)
        res = {"run": run, "labels": {"train": label_stats(ds, "train", names), "val": label_stats(ds, "val", names)},
               "map_by_iou_threshold": {}, "operating_conf_max_f1": round(conf, 3), "operating_point": op}
        for part, recs in (("val", val), ("train_sample_150", trn)):
            res["map_by_iou_threshold"][part] = {}
            for thr in (0.5, 0.3, 0.1):
                ap = average_precision(recs, thr, cls)
                res["map_by_iou_threshold"][part][f"iou_{thr}"] = {"mean": mean(ap), "by_class": named(ap),
                                                                 "class_agnostic": named(average_precision(recs, thr, cls, agnostic=True))["all"]}
        if "MAYBE_" in names:
            m = names.index("MAYBE_")
            ap = average_precision(val, 0.5, cls, drop=(m,))
            res["val_map50_without_MAYBE_class"] = {"mean": mean(ap), "by_class": named(ap)}
        res["val_errors_at_operating_conf"] = errors(val, conf, names)
        res["train_sample_errors_at_operating_conf"] = {k: v for k, v in errors(trn, conf, names).items()
                                                         if k in ("ground_truth_outcome", "prediction_outcome")}
        sheets(ds, val, conf, names)
        out[ds] = res
        print(ds, json.dumps(res["map_by_iou_threshold"], ensure_ascii=False), flush=True)
    (OUT / "yolo_diagnosis.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
