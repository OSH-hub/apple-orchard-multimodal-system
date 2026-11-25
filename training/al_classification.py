"""오프라인 액티브러닝(분류): PlantVillage 사과 잎 3클래스. 설계는 docs/액티브러닝_설계.md 3절.

서버 detection 환경에서 실행한다.
실행: python al_classification.py <gpu 번호> <seed> <main|low> [--test]
  --test: 같은 설정·같은 시드로 처음부터 다시 돌리며 회차마다 잠금 시험 분할도 평가한다(가중치를 저장하지 않았기 때문).
          선정은 후보 집합의 예측만 쓰므로 시험 평가가 선정에 영향을 주지 않는다. 출력은 runs/al_classification_test/ 이고 한 번만 돈다.
출력: ~/apple_p3/runs/al_classification/{setting}_s{seed}.json, val_probs/*.npy
"""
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
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

ROOT = Path.home() / "apple_p3"
DATA = ROOT / "data" / "plantvillage_apple"
OUT = ROOT / "runs" / "al_classification"
SPLIT_SEED = "P3-split-lock-20261123"
CLASSES = ["Apple___Apple_scab", "Apple___Cedar_apple_rust", "Apple___healthy"]
SETTINGS = {"main": (0.20, 0.15), "low": (0.05, 0.05)}
CFG = {"epochs": 12, "min_steps": 300, "lr": 1e-4, "wd": 0.05, "batch": 32, "smoothing": 0.1, "size": 224, "rounds": 2}
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class Leaves(Dataset):
    def __init__(self, rows, train):
        self.rows = rows
        if train:
            steps = [T.RandomResizedCrop(CFG["size"], scale=(0.6, 1.0)), T.RandomHorizontalFlip()]
        else:
            steps = [T.Resize((CFG["size"], CFG["size"]))]
        self.tf = T.Compose(steps + [T.ToTensor(), T.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        return self.tf(Image.open(DATA / r["relative_path"]).convert("RGB")), r["y"], i


def train_model(rows, seed, device):
    """갱신 횟수 = max(12에폭, 300회). 라벨이 적을 때 학습이 모자라지 않게 최소 횟수를 둔다."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    net = timm.create_model("resnet50", pretrained=True, num_classes=3).to(device)
    loader = DataLoader(Leaves(rows, True), batch_size=CFG["batch"], shuffle=True, num_workers=8,
                        drop_last=len(rows) > CFG["batch"])
    steps = max(CFG["epochs"] * len(loader), CFG["min_steps"])
    opt = torch.optim.AdamW(net.parameters(), lr=CFG["lr"], weight_decay=CFG["wd"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=CFG["lr"], total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda")
    loss_fn = nn.CrossEntropyLoss(label_smoothing=CFG["smoothing"])
    done = 0
    net.train()
    while done < steps:
        for x, y, _ in loader:
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                loss = loss_fn(net(x.to(device)), y.to(device))
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            done += 1
            if done >= steps:
                break
    return net


def probs(net, rows, device):
    net.eval()
    out = np.zeros((len(rows), 3), dtype=np.float64)
    with torch.no_grad(), torch.autocast("cuda"):
        for x, _, i in DataLoader(Leaves(rows, False), batch_size=128, num_workers=8):
            out[i.numpy()] = torch.softmax(net(x.to(device)).float(), 1).cpu().numpy()
    return out


def score(net, val, device, save=None):
    pr = probs(net, val, device)
    if save is not None:
        np.save(save, pr.astype(np.float32))  # 검증 표본별 확률(행 순서는 val_rows.csv)
    p = pr.argmax(1)
    y = np.array([r["y"] for r in val])
    f = []
    for c in range(3):
        tp, fp, fn = ((p == c) & (y == c)).sum(), ((p == c) & (y != c)).sum(), ((p != c) & (y == c)).sum()
        f.append(2 * tp / max(2 * tp + fp + fn, 1))
    return {"macro_f1": float(np.mean(f)), "accuracy": float((p == y).mean()), "f1_by_class": dict(zip(CLASSES, map(float, f)))}


def take(order, sizes, budget):
    """순서대로 묶음을 넣되 누적 영상 수가 budget에 닿으면 멈춘다."""
    picked, n = [], 0
    for g in order:
        if n >= budget:
            break
        picked.append(g)
        n += sizes[g]
    return picked


def main() -> int:
    global OUT
    gpu, seed, setting = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    with_test = "--test" in sys.argv
    if with_test:
        OUT = ROOT / "runs" / "al_classification_test"
        if (OUT / f"{setting}_s{seed}.json").exists():
            sys.exit("시험 평가 결과가 이미 있다. 한 번만 한다.")
    device = torch.device(f"cuda:{gpu}")
    init_frac, round_frac = SETTINGS[setting]
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [r for r in csv.DictReader(open(ROOT / "splits" / "plantvillage_apple_rgb.csv", encoding="utf-8"))
            if r["split"] in ("train", "val", "test")]
    for r in rows:
        r["y"] = CLASSES.index(r["class"])
    pool = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    test = [r for r in rows if r["split"] == "test"] if with_test else []
    groups = {}
    for r in pool:
        groups.setdefault(r["group_id"], []).append(r)
    sizes = {g: len(v) for g, v in groups.items()}
    n_pool = len(pool)
    hashed = sorted(groups, key=lambda g: hashlib.sha256(f"{SPLIT_SEED}|{seed}|{g}".encode()).hexdigest())
    rank = {g: i for i, g in enumerate(hashed)}
    # 초기 집합은 클래스별로 같은 비율을 뽑는다(저예산에서 한 클래스가 통째로 빠지는 것을 막는다)
    l0 = []
    for c in CLASSES:
        mine = [g for g in hashed if groups[g][0]["class"] == c]
        l0 += take(mine, sizes, round(init_frac * sum(sizes[g] for g in mine)))
    l0.sort(key=lambda g: rank[g])
    budget = round(round_frac * n_pool)
    flat = lambda gs: [r for g in gs for r in groups[g]]
    comp = lambda gs: {c: sum(r["class"] == c for r in flat(gs)) for c in CLASSES}
    pred_dir = OUT / "val_probs"
    pred_dir.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"val_rows_{setting}_s{seed}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["row", "relative_path", "class", "group_id"])
        w.writerows([i, r["relative_path"], r["class"], r["group_id"]] for i, r in enumerate(val))
    tag = f"{setting}_s{seed}"

    def evaluate(net, name):
        out = score(net, val, device, pred_dir / f"{name}.npy")
        if with_test:  # 시험 표본별 확률의 행 순서는 분할 CSV의 시험 행 순서
            out["test"] = score(net, test, device, pred_dir / f"{name}_test.npy")
        return out

    t0 = time.time()
    net0 = train_model(flat(l0), seed, device)
    base = {"round": 0, "labelled_images": len(flat(l0)), "labelled_groups": len(l0), "class_counts": comp(l0),
            **evaluate(net0, f"{tag}_r0"), "train_seconds": time.time() - t0}
    print(setting, seed, "round 0", base, flush=True)
    result = {"setting": setting, "seed": seed, "config": CFG, "pool_images": n_pool, "pool_groups": len(groups),
              "val_images": len(val), "test_images": len(test), "init_fraction": init_frac, "round_fraction": round_frac, "arms": {}}
    for arm in ("uncertainty", "random"):
        labelled, net, hist = list(l0), net0, [base]
        for rnd in (1, 2):
            done = set(labelled)
            rest = [g for g in hashed if g not in done]
            if arm == "uncertainty":
                rest_rows = flat(rest)
                p = probs(net, rest_rows, device)
                ent = -(p * np.log(p + 1e-12)).sum(1)
                gscore = {}
                for r, e in zip(rest_rows, ent):
                    gscore.setdefault(r["group_id"], []).append(e)
                order = sorted(rest, key=lambda g: (-np.mean(gscore[g]), rank[g]))  # 동점은 해시 순서
            else:
                order = rest  # 해시 순서
            new = take(order, sizes, budget)
            labelled += new
            t1 = time.time()
            net = train_model(flat(labelled), seed, device)
            h = {"round": rnd, "labelled_images": len(flat(labelled)), "labelled_groups": len(labelled),
                 "acquired_images": len(flat(new)), "acquired_class_counts": comp(new), "acquired_groups": new,
                 **evaluate(net, f"{tag}_{arm}_r{rnd}"), "train_seconds": time.time() - t1}
            print(setting, seed, arm, {k: v for k, v in h.items() if k != "acquired_groups"}, flush=True)
            hist.append(h)
        result["arms"][arm] = hist
        if arm == "random":
            # 잡음 바닥: 무작위 2회차와 같은 라벨 집합을 학습 난수만 바꿔 한 번 더 학습한다
            rep = evaluate(train_model(flat(labelled), seed + 100, device), f"{tag}_random_r2_repeat")
            result["noise_floor_repeat_of_random_r2"] = rep
            print(setting, seed, "repeat", rep, flush=True)
    result["seconds"] = time.time() - t0
    (OUT / f"{setting}_s{seed}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
