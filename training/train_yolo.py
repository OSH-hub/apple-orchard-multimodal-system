from __future__ import annotations

import json
import sys
from pathlib import Path

from ultralytics import RTDETR
from ultralytics import YOLO as _YOLO

ROOT = Path.home() / "apple_p3"


def YOLO(path):
    p = Path(path)
    return RTDETR(str(p)) if p.name.startswith("rtdetr") or "_rtdetr_" in p.parent.parent.name else _YOLO(str(p))
CONFIG = {
    "weights": "yolov8m.pt",
    "imgsz": 1280,
    "epochs": 100,
    "patience": 30,
    "batch": 8,
    "workers": 8,
    "optimizer": "auto",
    "deterministic": True,
}


def main() -> int:
    name, device = sys.argv[1], int(sys.argv[2])
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    tag = sys.argv[4] if len(sys.argv) > 4 else "baseline"
    conf = {**CONFIG, **(json.loads(sys.argv[5]) if len(sys.argv) > 5 else {})}
    run = f"{name}_{tag}_s{seed}"
    cfg = {k: v for k, v in conf.items() if k != "weights"}
    model = YOLO(str(ROOT / "weights" / conf["weights"]))
    model.train(data=str(ROOT / "yolo" / name / "data.yaml"), device=device, seed=seed,
                project=str(ROOT / "runs"), name=run, exist_ok=False, **cfg)
    out = ROOT / "runs" / run
    val = YOLO(str(out / "weights" / "best.pt")).val(
        data=str(ROOT / "yolo" / name / "data.yaml"), split="val", imgsz=conf["imgsz"],
        batch=conf["batch"], device=device, project=str(ROOT / "runs"), name=run + "_val", plots=True)
    summary = {
        "run": run, "dataset": name, "seed": seed, "tag": tag, "config": conf, "split_evaluated": "val",
        "map50": float(val.box.map50), "map50_95": float(val.box.map),
        "precision": float(val.box.mp), "recall": float(val.box.mr),
        "per_class": {val.names[c]: {"map50": float(val.box.ap50[i]), "precision": float(val.box.p[i]),
                                     "recall": float(val.box.r[i])} for i, c in enumerate(val.box.ap_class_index)},
    }
    (out / "val_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
