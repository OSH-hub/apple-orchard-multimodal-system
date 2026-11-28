import csv
import json
import sys
from pathlib import Path

import numpy as np
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).parent))
import diagnose_yolo as D

LOCKED = {"optima": ("all_five", "augx"), "erwiam_within": ("all_three", "baseline"), "erwiam_primary": ("all_four", "baseline")}
MODELS = {"optima": {"baseline": 1280, "aug": 1280, "x": 1280, "i1600": 1600, "augx": 1280},
          "erwiam_within": {"baseline": 1280, "aug": 1280, "x": 1280},
          "erwiam_primary": {"baseline": 1280, "aug": 1280, "x": 1280, "i1600": 1600}}
SETS = {"optima": {"all_five": ["baseline", "aug", "x", "i1600", "augx"], "top_three": ["augx", "aug", "x"]},
        "erwiam_within": {"all_three": ["baseline", "aug", "x"]},
        "erwiam_primary": {"all_four": ["baseline", "aug", "x", "i1600"], "top_three": ["aug", "baseline", "x"]}}
GROUPS = {"optima": ("optima_apple_scab_rgb.csv", "group_id"), "erwiam_within": ("erwiam_fireblight_detection.csv", "minute_group"),
          "erwiam_primary": ("erwiam_fireblight_detection.csv", "minute_group")}
IOU, BOOT, BOOT_SEED = 0.55, 2000, 0


def fuse(boxes, scores, n_models):
    order = np.argsort(-scores)
    fused, members = [], []
    for i in order:
        b, s = boxes[i], scores[i]
        k = -1
        if fused:
            iou = D.iou_matrix(b[None], np.array(fused))[0]
            if iou.max() >= IOU:
                k = int(iou.argmax())
        if k < 0:
            fused.append(b.copy()); members.append([(b, s)])
        else:
            members[k].append((b, s))
            w = np.array([m[1] for m in members[k]])
            fused[k] = (np.array([m[0] for m in members[k]]) * w[:, None]).sum(0) / w.sum()
    out_s = [np.mean([m[1] for m in ms]) * min(len(ms), n_models) / n_models for ms in members]
    return np.array(fused).reshape(-1, 4), np.array(out_s)


def at_conf(recs, conf):
    tp = sum(int((D.match(r, 0.5, min_conf=conf) >= 0).sum()) for r in recs)
    n_pred, n_gt = sum(int((r["ps"] >= conf).sum()) for r in recs), sum(len(r["gt"]) for r in recs)
    p, r = tp / max(n_pred, 1), tp / max(n_gt, 1)
    return {"precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-9)}


def per_image(recs, classes):
    out = []
    for rec in recs:
        row = {}
        for c in classes:
            gm, pm = rec["gc"] == c, rec["pc"] == c
            sub = {"gt": rec["gt"][gm], "gc": rec["gc"][gm], "pb": rec["pb"][pm], "pc": rec["pc"][pm], "ps": rec["ps"][pm]}
            row[c] = (D.match(sub, 0.5, agnostic=True) >= 0, sub["ps"], int(gm.sum()))
        out.append(row)
    return out


def mean_ap(rows, idx, classes):
    aps = []
    for c in classes:
        n_gt = sum(rows[i][c][2] for i in idx)
        if n_gt == 0:
            continue
        t = np.concatenate([rows[i][c][0] for i in idx]).astype(float)
        s = np.concatenate([rows[i][c][1] for i in idx])
        if len(t) == 0:
            aps.append(0.0)
            continue
        t = t[np.argsort(-s)]
        rc = np.concatenate([[0], np.cumsum(t) / n_gt, [1]])
        pr = np.concatenate([[1], np.cumsum(t) / (np.arange(len(t)) + 1), [0]])
        pr = np.flip(np.maximum.accumulate(np.flip(pr)))
        aps.append(float(np.mean(np.interp(np.linspace(0, 1, 101), rc, pr))))
    return float(np.mean(aps)) if aps else float("nan")


def image_groups(ds, imgs):
    name, col = GROUPS[ds]
    with open(D.ROOT / "splits" / name, encoding="utf-8-sig", newline="") as f:
        table = {Path(r["image"]).stem: r[col] for r in csv.DictReader(f)}
    groups = {}
    for i, p in enumerate(imgs):
        groups.setdefault(table[p.stem], []).append(i)
    return list(groups.values())


def main():
    ds, gpu = sys.argv[1], int(sys.argv[2])
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    mode = sys.argv[4] if len(sys.argv) > 4 else "val"
    assert mode in ("val", "check", "test")
    PART = "test" if mode == "test" else "val"
    val_file = D.OUT / f"ensemble_{ds}_s{seed}.json"
    out_file = D.ROOT / "runs" / "locked_test" / f"detection_{ds}_s{seed}.json" if mode == "test" else val_file
    if mode == "test" and out_file.exists():
        sys.exit(f"{out_file} 가 이미 있다. 시험 평가는 한 번만 한다.")
    fixed = json.loads(val_file.read_text(encoding="utf-8")) if mode != "val" else None
    keep_set, keep_single = LOCKED[ds] if mode == "test" else (None, None)
    names = D.NAMES[ds]
    classes = list(range(len(names)))
    imgs = D.load(ds, PART)
    groups = image_groups(ds, imgs)
    rng = np.random.default_rng(BOOT_SEED)
    draws = {"group": [np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))]) for _ in range(BOOT)],
             "image": [rng.integers(0, len(imgs), len(imgs)) for _ in range(BOOT)]}
    everything = np.arange(len(imgs))

    def ci(values):
        return [round(float(v), 3) for v in np.nanpercentile(values, [2.5, 97.5])]

    def summary(recs, cls=classes, cls_names=names, val=None):
        ap = D.average_precision(recs, 0.5, cls)
        if val is None:
            conf, op = D.operating_conf(recs)
        else:
            conf = val["operating_conf_max_f1"]
            op = at_conf(recs, conf)
            if mode == "check":
                print("  check", {k: (round(op[k], 3), val[k]) for k in op}, flush=True)
        rows = per_image(recs, cls)
        boot = {u: np.array([mean_ap(rows, d, cls) for d in ds_]) for u, ds_ in draws.items()}
        assert abs(mean_ap(rows, everything, cls) - float(np.mean(list(ap.values())))) < 1e-9
        res = {"map50": round(float(np.mean(list(ap.values()))), 3),
               "map50_ci95": {u: ci(b) for u, b in boot.items()},
               "by_class": {cls_names[k]: round(v, 3) for k, v in ap.items()},
               "operating_conf_max_f1" if val is None else "operating_conf_fixed_from_val": round(conf, 3),
               **{k: round(v, 3) for k, v in op.items()}}
        return res, boot

    preds, boots = {}, {}
    out = {"note": "locked test split; frozen configuration of protocol 4-4; confidence thresholds fixed from validation; evaluated once"
                   if mode == "test" else "validation split only; no new training", "split": PART, "dataset": ds, "seed": seed, "fusion_iou": IOU,
           "bootstrap": {"group_unit": GROUPS[ds][1], "groups": len(groups), "group_sizes": sorted(map(len, groups), reverse=True),
                         "images": len(imgs), "draws": BOOT, "seed": BOOT_SEED,
                         "note": "group은 촬영 묶음 단위, image는 영상 단위 재표집. 묶음 수가 적으면 group 구간은 불안정하고 image 구간은 영상 간 의존을 무시해 좁게 나온다."},
           "single": {}, "ensemble": {}}
    for tag, size in MODELS[ds].items():
        D.IMGSZ = size
        preds[tag] = D.predict(YOLO(str(D.ROOT / "runs" / f"{ds}_{tag}_s{seed}" / "weights" / "best.pt")), ds, PART, imgs, gpu)
        if keep_single in (None, tag):
            out["single"][tag], boots[tag] = summary(preds[tag], val=fixed and fixed["single"][tag])
            print(ds, seed, tag, out["single"][tag], flush=True)
    for name, tags in SETS[ds].items():
        if keep_set not in (None, name):
            continue
        recs = []
        for k in range(len(imgs)):
            pb, ps, pc = [], [], []
            for c in classes:
                b = np.concatenate([preds[t][k]["pb"][preds[t][k]["pc"] == c] for t in tags])
                s = np.concatenate([preds[t][k]["ps"][preds[t][k]["pc"] == c] for t in tags])
                if len(s):
                    fb, fs = fuse(b, s, len(tags))
                    pb.append(fb); ps.append(fs); pc.append(np.full(len(fs), c))
            recs.append({**preds[tags[0]][k], "pb": np.concatenate(pb).reshape(-1, 4) if pb else np.zeros((0, 4)),
                         "ps": np.concatenate(ps) if ps else np.zeros(0), "pc": np.concatenate(pc).astype(int) if pc else np.zeros(0, int)})
        res, boot = summary(recs, val=fixed and fixed["ensemble"][name])
        res["minus_single_paired"] = {t: {"difference": round(res["map50"] - out["single"][t]["map50"], 3),
                                          "ci95": {u: ci(boot[u] - boots[t][u]) for u in boot},
                                          "share_of_draws_above_zero": {u: round(float(np.nanmean((boot[u] - boots[t][u] > 0)[~np.isnan(boot[u])])), 3)
                                                                        for u in boot}}
                                      for t in out["single"]}
        out["ensemble"][name] = {"models": tags, **res}
        print(ds, seed, name, out["ensemble"][name], flush=True)
    if ds.startswith("erwiam"):
        D.IMGSZ = 1280
        two = D.predict(YOLO(str(D.ROOT / "runs" / f"{ds}_merged_baseline_s{seed}" / "weights" / "best.pt")), ds, PART, imgs, gpu)
        for r in two:
            r["gc"] = np.minimum(r["gc"], 1)
        out["two_class_model"], _ = summary(two, [0, 1], ["FLOWER", "SYMPTOM"], val=fixed and fixed["two_class_model"])
        print(ds, seed, "two_class", out["two_class_model"], flush=True)
    if mode != "check":
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
