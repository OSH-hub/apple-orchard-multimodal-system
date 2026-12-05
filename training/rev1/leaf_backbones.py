from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import timm
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import al_classification as ac

ROOT = Path.home() / "apple_p3"
OUT = ROOT / "runs" / "rev1_leaf_backbones"
BACKBONES = {
    "resnet50": "resnet50.a1_in1k",
    "efficientnetv2_s": "tf_efficientnetv2_s.in21k_ft_in1k",
    "mobilenetv3_large": "mobilenetv3_large_100.ra_in1k",
    "convnext_tiny": "convnext_tiny.fb_in22k_ft_in1k",
    "vit_b16": "vit_base_patch16_224.augreg2_in21k_ft_in1k",
}


def main() -> int:
    gpu, bb, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    OUT.mkdir(parents=True, exist_ok=True)
    dst = OUT / f"{bb}_s{seed}.json"
    if dst.exists():
        sys.exit("이미 평가했다.")
    device = torch.device(f"cuda:{gpu}")
    real = timm.create_model
    ac.timm.create_model = lambda name, **kw: real(BACKBONES[bb], **kw)
    rows = [r for r in csv.DictReader(open(ROOT / "splits" / "plantvillage_apple_rgb.csv", encoding="utf-8"))
            if r["split"] in ("train", "val", "test")]
    for r in rows:
        r["y"] = ac.CLASSES.index(r["class"])
    tr = [r for r in rows if r["split"] == "train"]
    va = [r for r in rows if r["split"] == "val"]
    te = [r for r in rows if r["split"] == "test"]
    t0 = time.time()
    net = ac.train_model(tr, seed, device)
    secs = time.time() - t0
    nparam = sum(p.numel() for p in net.parameters())
    out = {"backbone": bb, "timm_name": BACKBONES[bb], "seed": seed, "config": ac.CFG, "params": nparam,
           "train_images": len(tr), "train_seconds": secs,
           "val": ac.score(net, va, device, OUT / f"{bb}_s{seed}_val.npy"),
           "test": ac.score(net, te, device, OUT / f"{bb}_s{seed}_test.npy")}
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
