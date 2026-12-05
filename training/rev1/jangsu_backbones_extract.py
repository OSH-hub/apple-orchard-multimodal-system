import csv, sys
from pathlib import Path
import numpy as np, timm, torch
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent))
from leaf_backbones import BACKBONES
SRC = Path.home() / "apple_smartfarm" / "data"
OUT = Path.home() / "apple_p3" / "fusion" / "rev1"
gpu, bb = sys.argv[1], sys.argv[2]
OUT.mkdir(parents=True, exist_ok=True)
items = []
for part in ("train", "val"):
    for r in csv.DictReader(open(SRC / "crops" / f"{part}_meta.csv", encoding="utf-8")):
        if r["status"] == "ok" and Path(r["file"]).exists():
            items.append(r)
meta = list(csv.DictReader(open(Path.home() / "apple_p3" / "fusion" / "jangsu_meta.csv", encoding="utf-8")))
assert [r["objkey"] for r in items] == [m["objkey"] for m in meta]
dev = torch.device(f"cuda:{gpu}")
model = timm.create_model(BACKBONES[bb], pretrained=True, num_classes=0).eval().to(dev)
tf = timm.data.create_transform(**timm.data.resolve_data_config({}, model=model))
embs = []
with torch.no_grad():
    for i in range(0, len(items), 256):
        x = torch.stack([tf(Image.open(r["file"]).convert("RGB")) for r in items[i:i + 256]]).to(dev)
        with torch.autocast("cuda"):
            embs.append(model(x).float().cpu().numpy().astype(np.float16))
np.save(OUT / f"jangsu_emb_{bb}.npy", np.concatenate(embs))
print(bb, len(items))
