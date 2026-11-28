import json
import sys
from pathlib import Path

import numpy as np
from ultralytics import RTDETR, YOLO

sys.path.insert(0, str(Path(__file__).parent))
import diagnose_yolo as D
import eval_ensemble as E


def main():
    ds, tag, gpu, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    out_file = D.ROOT / "runs" / "locked_test" / f"comparison_{ds}_{tag}_s{seed}.json"
    if out_file.exists():
        sys.exit(f"{out_file} 가 이미 있다. 시험 평가는 한 번만 한다.")
    merged = ds.endswith("_merged")
    src = ds.replace("_merged", "")
    names = ["FLOWER", "SYMPTOM"] if merged else D.NAMES[src]
    classes = list(range(len(names)))
    weights = D.ROOT / "runs" / f"{ds}_{tag}_s{seed}" / "weights" / "best.pt"
    model = (RTDETR if tag == "rtdetr" else YOLO)(str(weights))
    D.IMGSZ = 1280

    def run(part):
        imgs = D.load(src, part)
        recs = D.predict(model, src, part, imgs, gpu)
        if merged:
            for r in recs:
                r["gc"] = np.minimum(r["gc"], 1)
        return imgs, recs

    _, val = run("val")
    conf, op_val = D.operating_conf(val)
    val_ap = D.average_precision(val, 0.5, classes)
    imgs, test = run("test")
    ap = D.average_precision(test, 0.5, classes)
    groups = E.image_groups(src, imgs)
    rng = np.random.default_rng(E.BOOT_SEED)
    rows = E.per_image(test, classes)
    boot = [E.mean_ap(rows, np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))]), classes) for _ in range(E.BOOT)]
    out = {"note": "comparison model, protocol 4-6; confidence threshold fixed from validation; test evaluated once",
           "dataset": ds, "model": tag, "seed": seed, "weights": str(weights.relative_to(D.ROOT)),
           "val": {"map50": round(float(np.mean(list(val_ap.values()))), 3), "operating_conf_max_f1": round(conf, 3),
                   **{k: round(v, 3) for k, v in op_val.items()}},
           "test": {"map50": round(float(np.mean(list(ap.values()))), 3),
                    "map50_ci95_group": [round(float(v), 3) for v in np.nanpercentile(boot, [2.5, 97.5])],
                    "by_class": {names[k]: round(v, 3) for k, v in ap.items()}, "operating_conf_fixed_from_val": round(conf, 3),
                    **{k: round(v, 3) for k, v in E.at_conf(test, conf).items()}, "groups": len(groups), "images": len(imgs)}}
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(ds, tag, seed, out["val"], out["test"], flush=True)


if __name__ == "__main__":
    main()
