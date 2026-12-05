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
CROPS = Path.home() / "apple_smartfarm" / "data" / "crops"
OUT = ROOT / "runs" / "jangsu_ft"
SEED = "P3-split-lock-20261123"
SENSORS = ["soil_ec", "soil_t", "soil_h", "soil_p", "temp", "hum", "sun"]
GRADES = ["A", "B", "C"]
CFG = {"epochs": 15, "lr": 1e-4, "wd": 0.05, "batch": 64, "smoothing": 0.1, "size": 224, "seed": 0}
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class Crops(Dataset):
    def __init__(self, rows, sens, train):
        self.rows, self.sens = rows, sens
        if train:
            steps = [T.RandomResizedCrop(CFG["size"], scale=(0.6, 1.0)), T.RandomHorizontalFlip()]
        else:
            steps = [T.Resize((CFG["size"], CFG["size"]))]
        self.tf = T.Compose(steps + [T.ToTensor(), T.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        return self.tf(Image.open(r["file"]).convert("RGB")), torch.tensor(self.sens[i]), r["y"], r["i"]


class Net(nn.Module):
    def __init__(self, joint):
        super().__init__()
        self.backbone = timm.create_model("resnet50", pretrained=True, num_classes=0)
        self.joint = joint
        self.sensor = nn.Sequential(nn.Linear(len(SENSORS), 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU()) if joint else None
        self.head = nn.Linear(2048 + (32 if joint else 0), 3)

    def forward(self, x, s):
        f = self.backbone(x)
        if self.joint:
            f = torch.cat([f, self.sensor(s)], 1)
        return self.head(f)


def macro_f1(y, p):
    f = []
    for c in range(3):
        tp, fp, fn = ((p == c) & (y == c)).sum(), ((p == c) & (y != c)).sum(), ((p != c) & (y == c)).sum()
        f.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(f))


def infer(net, loader, device):
    net.eval()
    probs, index = [], []
    with torch.no_grad(), torch.autocast("cuda"):
        for x, s, _, i in loader:
            probs.append(torch.softmax(net(x.to(device), s.to(device)).float(), 1).cpu().numpy())
            index.append(i.numpy())
    return np.concatenate(index), np.concatenate(probs)


def main() -> int:
    protocol, mode, gpu = sys.argv[1], sys.argv[2], sys.argv[3]
    device = torch.device(f"cuda:{gpu}")
    OUT.mkdir(parents=True, exist_ok=True)
    meta = list(csv.DictReader(open(ROOT / "fusion" / "jangsu_meta.csv", encoding="utf-8")))
    farm_fold = {r["farm"]: int(r["farm_fold"]) for r in
                 csv.DictReader(open(ROOT / "splits" / "aihub_jangsu_apple_farms.csv", encoding="utf-8"))}
    for i, r in enumerate(meta):
        r["i"], r["y"] = i, GRADES.index(r["grade"])
        name = r["objkey"].replace("|", "_") + ".jpg"
        r["file"] = str(CROPS / r["p1_part"] / r["kind"] / name)
        if protocol == "farm":
            r["fold"] = farm_fold[r["pos"]]
        else:
            r["fold"] = int(hashlib.sha256(f"{SEED}|{r['objkey']}".encode()).hexdigest(), 16) % 5
    assert all(Path(r["file"]).exists() for r in meta[::500])
    sens_all = np.array([[float(r[s]) for s in SENSORS] for r in meta], dtype=np.float32)
    y_all = np.array([r["y"] for r in meta])
    out_rows, log = [], []
    for k in range(5):
        torch.manual_seed(CFG["seed"])
        np.random.seed(CFG["seed"])
        test = [r for r in meta if r["fold"] == k]
        val = [r for r in meta if r["fold"] == (k + 1) % 5]
        train = [r for r in meta if r["fold"] not in (k, (k + 1) % 5)]
        tr_idx = [r["i"] for r in train]
        mu, sd = sens_all[tr_idx].mean(0), sens_all[tr_idx].std(0) + 1e-6

        def loader(rows, is_train):
            sens = (sens_all[[r["i"] for r in rows]] - mu) / sd
            return DataLoader(Crops(rows, sens, is_train), batch_size=CFG["batch"], shuffle=is_train, num_workers=8,
                              drop_last=is_train, pin_memory=True)

        ltr, lva, lte = loader(train, True), loader(val, False), loader(test, False)
        net = Net(mode == "joint").to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=CFG["lr"], weight_decay=CFG["wd"])
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=CFG["lr"], total_steps=CFG["epochs"] * len(ltr), pct_start=0.1)
        scaler = torch.amp.GradScaler("cuda")
        loss_fn = nn.CrossEntropyLoss(label_smoothing=CFG["smoothing"])
        best, t0 = (-1.0, 0, None, None), time.time()
        for ep in range(CFG["epochs"]):
            net.train()
            for x, s, y, _ in ltr:
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda"):
                    loss = loss_fn(net(x.to(device), s.to(device)), y.to(device))
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
            iv, pv = infer(net, lva, device)
            f = macro_f1(y_all[iv], pv.argmax(1))
            if f > best[0]:
                best = (f, ep + 1, (iv, pv), infer(net, lte, device))
            print(protocol, mode, "fold", k, "epoch", ep + 1, "val macro-F1 %.4f" % f, "best %.4f@%d" % best[:2],
                  "%.0fs" % (time.time() - t0), flush=True)
        for split, (idx, p) in (("val", best[2]), ("test", best[3])):
            for i, pr in zip(idx, p):
                out_rows.append([meta[i]["objkey"], meta[i]["pos"], k, split, meta[i]["grade"]] + [f"{v:.5f}" for v in pr])
        log.append({"fold": k, "best_epoch": best[1], "val_macro_f1": best[0], "n_train": len(train), "seconds": time.time() - t0})
    with open(OUT / f"{protocol}_{mode}_preds.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["objkey", "farm", "test_fold", "split", "grade", "p_A", "p_B", "p_C"])
        w.writerows(out_rows)
    (OUT / f"{protocol}_{mode}_log.json").write_text(json.dumps({"config": CFG, "folds": log}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
