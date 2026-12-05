import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import diagnose_yolo as D
import eval_ensemble as E
from fusion_controls import fuse_recs, pr_curve
ROOT = Path.home() / "apple_p3"; SRC = ROOT / "data" / "optima_ms" / "ms"; BANDS = ("b1", "b2", "b3"); IMGSZ = 704

def prep():
    for i, b in enumerate(BANDS, 1):
        ds = ROOT / "yolo" / f"optima_ms_{b}"
        for part, src in (("train", "train"), ("val", "val"), ("test", "test")):
            (ds / "images" / part).mkdir(parents=True, exist_ok=True); (ds / "labels" / part).mkdir(parents=True, exist_ok=True)
            for p in sorted((SRC / src / f"image0{i}").glob("*.png")):
                a = ds / "images" / part / p.name
                if not a.exists(): a.symlink_to(p)
                lab = SRC / src / "labels" / (p.stem + ".txt")
                (ds / "labels" / part / (p.stem + ".txt")).write_text(lab.read_text() if lab.exists() else "")
        (ds / "data.yaml").write_text(f"path: {ds}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: apple_scab\n")
        print(b, {part: len(list((ds / 'images' / part).iterdir())) for part in ('train', 'val', 'test')})

def evaluate(gpu):
    from ultralytics import YOLO
    D.IMGSZ = IMGSZ
    out = {"imgsz": IMGSZ, "bootstrap_unit": "image", "seeds": {}}
    for b in BANDS: D.NAMES[f"optima_ms_{b}"] = ["apple_scab"]
    for s in (0, 1, 2):
        preds = {}
        for b in BANDS:
            ds = f"optima_ms_{b}"; m = YOLO(str(ROOT / "runs" / f"{ds}_baseline_s{s}" / "weights" / "best.pt"))
            for part in ("val", "test"): preds[(b, part)] = D.predict(m, ds, part, D.load(ds, part), gpu)
        n = len(preds[("b1", "test")]); rng = np.random.default_rng(E.BOOT_SEED)
        draws = [rng.integers(0, n, n) for _ in range(E.BOOT)]
        def score(v, t):
            conf, _ = D.operating_conf(v); rows = E.per_image(t, [0])
            boot = np.array([E.mean_ap(rows, d, [0]) for d in draws])
            return {"map50": round(E.mean_ap(rows, np.arange(n), [0]), 4), "conf_fixed_from_val": round(conf, 3),
                    **{k: round(x, 4) for k, x in E.at_conf(t, conf).items()}, "ci95": np.nanpercentile(boot, [2.5, 97.5]).round(3).tolist()}, boot, rows
        res, boots = {}, {}
        for b in BANDS: res[b], boots[b], _ = score(preds[(b, "val")], preds[(b, "test")])
        fv = fuse_recs([preds[(b, "val")] for b in BANDS], [0]); ft = fuse_recs([preds[(b, "test")] for b in BANDS], [0])
        res["fusion_3bands"], fb, rows = score(fv, ft)
        res["fusion_minus_band"] = {b: {"difference": round(res["fusion_3bands"]["map50"] - res[b]["map50"], 4),
                                        "ci95": np.nanpercentile(fb - boots[b], [2.5, 97.5]).round(3).tolist()} for b in BANDS}
        res["pr_fusion"] = pr_curve(rows, np.arange(n), [0])
        out["seeds"][s] = res; print(s, {k: v for k, v in res.items() if k != "pr_fusion"}, flush=True)
    dst = ROOT / "runs" / "rev1_ms" / "ms_detection.json"; dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=1))

if __name__ == "__main__":
    prep() if sys.argv[1] == "prep" else evaluate(int(sys.argv[2]))
