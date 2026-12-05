from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image
from ultralytics import YOLO

ROOT = Path.home() / "apple_p3"
DS = ROOT / "yolo" / "erwiam_primary"
OUT = ROOT / "runs" / "rev1_al_newvisit"
SPLIT_SEED = "P3-split-lock-20261123"
NEW_VISIT = "V5_20220622_KGH"
CFG = {"weights": "yolov8m.pt", "imgsz": 1280, "epochs": 60, "batch": 8, "workers": 8,
       "round_fraction": 0.10, "rounds": 3, "predict_conf": 0.1}
NAMES = ["FLOWER", "SHOOT_", "MAYBE_", "LEAF__"]
ARMS = ("uncertainty", "random", "coreset")


def partition():
    rows = [r for r in csv.DictReader(open(ROOT / "splits" / "erwiam_fireblight_detection.csv", encoding="utf-8"))
            if r["visit_group"] == NEW_VISIT]
    bursts = sorted({r["minute_group"] for r in rows},
                    key=lambda b: hashlib.sha256(f"{SPLIT_SEED}|newvisit|{b}".encode()).hexdigest())
    pool_b = set(bursts[: len(bursts) // 2])
    pool = sorted(DS / "images" / "test" / Path(r["image"]).name for r in rows if r["minute_group"] in pool_b)
    test = sorted(DS / "images" / "test" / Path(r["image"]).name for r in rows if r["minute_group"] not in pool_b)
    assert all(p.exists() for p in pool + test)
    return pool, test, sorted(pool_b), sorted(set(bursts) - pool_b)


def workdir(seed, pool, test):
    work = OUT / f"s{seed}"
    for part, imgs in (("train", sorted((DS / "images" / "train").iterdir()) + pool),
                       ("val", sorted((DS / "images" / "val").iterdir())), ("test", test)):
        (work / "images" / part).mkdir(parents=True, exist_ok=True)
        (work / "labels" / part).mkdir(parents=True, exist_ok=True)
        for p in imgs:
            a = work / "images" / part / p.name
            if not a.exists():
                a.symlink_to(p.resolve())
            b = work / "labels" / part / (p.stem + ".txt")
            src = DS / "labels" / p.parent.name / (p.stem + ".txt")
            if not b.exists():
                b.write_text(src.read_text(encoding="utf-8") if src.exists() else "", encoding="utf-8")
    return work


def fit(images, tag, seed, gpu, work):
    lst = work / f"{tag}_train.txt"
    lst.write_text("\n".join(str(work / "images" / "train" / p.name) for p in images) + "\n", encoding="utf-8")
    yaml = work / f"{tag}.yaml"
    yaml.write_text("\n".join([f"path: {work}", f"train: {lst}", "val: images/val", "test: images/test", "names:"]
                              + [f"  {i}: {n}" for i, n in enumerate(NAMES)]) + "\n", encoding="utf-8")
    run = f"s{seed}_{tag}"
    t0 = time.time()
    last = OUT / "train" / run / "weights" / "last.pt"
    res = OUT / "train" / run / "results.csv"
    if not (last.exists() and res.exists() and len(res.read_text().strip().splitlines()) == CFG["epochs"] + 1):
        model = YOLO(str(ROOT / "weights" / CFG["weights"]))
        model.train(data=str(yaml), imgsz=CFG["imgsz"], epochs=CFG["epochs"], patience=CFG["epochs"], batch=CFG["batch"],
                    workers=CFG["workers"], device=gpu, seed=seed, deterministic=True,
                    project=str(OUT / "train"), name=run, exist_ok=True, plots=False)
        last = Path(model.trainer.last)
    m = YOLO(str(last))
    out = {"train_seconds": time.time() - t0}
    for split in ("val", "test"):
        v = m.val(data=str(yaml), split=split, imgsz=CFG["imgsz"], batch=CFG["batch"], device=gpu, plots=False,
                  save_json=True, project=str(OUT / split), name=run, exist_ok=True)
        out[split] = {"map50": float(v.box.map50), "map50_95": float(v.box.map), "precision": float(v.box.mp),
                      "recall": float(v.box.mr),
                      "map50_by_class": {v.names[c]: float(v.box.ap50[i]) for i, c in enumerate(v.box.ap_class_index)}}
    return m, out


def uncertainty(model, images, gpu):
    out = {}
    for p in images:
        r = model.predict(str(p), imgsz=CFG["imgsz"], conf=CFG["predict_conf"], device=gpu, verbose=False)
        assert len(r) == 1 and Path(r[0].path).name == p.name
        c = r[0].boxes.conf.cpu().numpy()
        out[p] = float(np.mean(1 - c)) if len(c) else 1.0
    return out


def features(images, gpu):
    net = timm.create_model("resnet50.a1_in1k", pretrained=True, num_classes=0).to(f"cuda:{gpu}").eval()
    cfg = timm.data.resolve_data_config({}, model=net)
    tf = timm.data.create_transform(**cfg)
    out = {}
    with torch.no_grad():
        for p in images:
            x = tf(Image.open(p).convert("RGB"))[None].to(f"cuda:{gpu}")
            f = net(x).float().cpu().numpy()[0]
            out[p.name] = f / (np.linalg.norm(f) + 1e-12)
    return out


def k_center(cand, labelled, feat, budget):
    C = np.stack([feat[p.name] for p in cand])
    L = np.stack([feat[p.name] for p in labelled])
    d = ((C[:, None, :] - L[None]) ** 2).sum(-1).min(1)
    picked = []
    for _ in range(budget):
        j = int(np.argmax(d))
        picked.append(cand[j])
        d = np.minimum(d, ((C - C[j]) ** 2).sum(-1))
        d[j] = -1
    return picked


def main() -> int:
    gpu, seed = int(sys.argv[1]), int(sys.argv[2])
    OUT.mkdir(parents=True, exist_ok=True)
    dst = OUT / f"s{seed}.json"
    if dst.exists():
        sys.exit("이미 평가했다.")
    pool, test, pool_b, test_b = partition()
    work = workdir(seed, pool, test)
    base_train = sorted((DS / "images" / "train").iterdir())
    hashed = sorted(pool, key=lambda p: hashlib.sha256(f"{SPLIT_SEED}|{seed}|{p.stem}".encode()).hexdigest())
    rank = {p: i for i, p in enumerate(hashed)}
    budget = round(CFG["round_fraction"] * len(pool))
    feat = features(base_train + pool, gpu)
    t0 = time.time()
    model0, s0 = fit(base_train, "r0", seed, gpu, work)
    base = {"round": 0, "new_visit_labelled": 0, **s0}
    print("seed", seed, base, flush=True)
    result = {"seed": seed, "config": CFG, "base_train_images": len(base_train), "pool_images": len(pool),
              "test_images": len(test), "pool_bursts": len(pool_b), "test_bursts": len(test_b),
              "round_budget": budget, "arms": {}}
    for arm in ARMS:
        chosen, model, hist = [], model0, [base]
        for rnd in range(1, CFG["rounds"] + 1):
            done = set(chosen)
            rest = [p for p in hashed if p not in done]
            if arm == "uncertainty":
                u = uncertainty(model, rest, gpu)
                new = sorted(rest, key=lambda p: (-u[p], rank[p]))[:budget]
            elif arm == "random":
                new = rest[:budget]
            else:
                new = k_center(rest, base_train + chosen, feat, budget)
            chosen += new
            model, s = fit(base_train + chosen, f"{arm}_r{rnd}", seed, gpu, work)
            h = {"round": rnd, "new_visit_labelled": len(chosen), "acquired": [p.name for p in new], **s}
            print("seed", seed, arm, {k: v for k, v in h.items() if k != "acquired"}, flush=True)
            hist.append(h)
        result["arms"][arm] = hist
    result["seconds"] = time.time() - t0
    dst.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
