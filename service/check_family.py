import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "training"))
import app
import diagnose_yolo as D


def main():
    tmp = Path(tempfile.mkdtemp(prefix="family_check_"))
    try:
        d = tmp / "detect_fireblight_rtdetr"
        d.mkdir()
        w = D.ROOT / "runs" / "erwiam_within_merged_rtdetr_s0" / "weights" / "best.pt"
        (d / "weights.pt").symlink_to(w)
        (d / "meta.json").write_text(json.dumps({"version": "detect_fireblight_rtdetr", "task": "fireblight", "family": "rtdetr",
                                                 "imgsz": 1280, "names": {"0": "FLOWER", "1": "SYMPTOM"}}), encoding="utf-8")
        app.MODELS = tmp
        reg = app.Registry(0)
        from ultralytics import RTDETR
        direct = RTDETR(str(w))
        imgs = D.load("erwiam_within", "val")[:20]
        n, worst = 0, 0.0
        for item in imgs:
            path = item["path"] if isinstance(item, dict) else item
            img = Image.open(path).convert("RGB")
            b, s, c = reg.detect_boxes("detect_fireblight_rtdetr", img)
            r = direct.predict(img, imgsz=1280, conf=app.LIST_CONF, device=0, verbose=False)[0]
            s2 = r.boxes.conf.cpu().numpy()
            assert len(s) == len(s2), (len(s), len(s2))
            if len(s):
                worst = max(worst, float(np.abs(np.sort(s) - np.sort(s2)).max()))
            n += len(s)
        print(json.dumps({"model_class": type(reg.detector("detect_fireblight_rtdetr")).__name__, "active": reg.active.get("fireblight"),
                          "images": len(imgs), "boxes": n, "max_conf_diff": round(worst, 6)}))
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
