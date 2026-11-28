from __future__ import annotations

import csv
import hashlib
import sys
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image

SRC = Path.home() / "apple_smartfarm" / "data"
OUT = Path.home() / "apple_p3" / "fusion"
SENSORS = ["soil_ec", "soil_t", "soil_h", "soil_p", "temp", "hum", "sun"]


def main() -> int:
    device = torch.device(f"cuda:{sys.argv[1]}")
    OUT.mkdir(parents=True, exist_ok=True)
    best = {}
    manifest = SRC / "splits" / "manifest.csv"
    with open(manifest, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            k = f'{r["date"]}|{r["kind"]}|{r["pos"]}|{r["tree"]}|{r["obj"]}'
            score = 0 if r["ang"] == "0" else int(r["ang"] or 999)
            if k not in best or score < best[k][0]:
                best[k] = (score, r)
    items = []
    for part in ("train", "val"):
        for r in csv.DictReader(open(SRC / "crops" / f"{part}_meta.csv", encoding="utf-8")):
            if r["status"] == "ok" and Path(r["file"]).exists():
                items.append((part, r))
    model = timm.create_model("resnet50", pretrained=True, num_classes=0).eval().to(device)
    tf = timm.data.create_transform(**timm.data.resolve_data_config({}, model=model))
    emb = np.zeros((len(items), 2048), dtype=np.float16)
    with torch.no_grad():
        for i in range(0, len(items), 256):
            batch = torch.stack([tf(Image.open(r["file"]).convert("RGB")) for _, r in items[i:i + 256]]).to(device)
            with torch.autocast("cuda"):
                emb[i:i + 256] = model(batch).float().cpu().numpy().astype(np.float16)
            print(i, len(items), flush=True)
    np.save(OUT / "jangsu_emb.npy", emb)
    with open(OUT / "jangsu_meta.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["row", "objkey", "p1_part", "kind", "pos", "tree", "date", "grade", "nir", "sugar"] + SENSORS)
        for i, (part, r) in enumerate(items):
            m = best[r["objkey"]][1]
            w.writerow([i, r["objkey"], part, r["kind"], r["pos"], r["tree"], r["date"], r["grade"], r["nir"], r["sugar"]]
                       + [m[s] for s in SENSORS])
    print("rows", len(items), "manifest sha256", hashlib.sha256(manifest.read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    sys.exit(main())
