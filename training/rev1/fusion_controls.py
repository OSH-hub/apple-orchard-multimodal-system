from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import diagnose_yolo as D
import eval_ensemble as E

OUT = D.ROOT / "runs" / "rev1_fusion_controls"
SEEDS = (0, 1, 2)


def fuse_recs(pred_lists, classes):
    n = len(pred_lists)
    recs = []
    for k in range(len(pred_lists[0])):
        pb, ps, pc = [], [], []
        for c in classes:
            b = np.concatenate([pl[k]["pb"][pl[k]["pc"] == c] for pl in pred_lists])
            s = np.concatenate([pl[k]["ps"][pl[k]["pc"] == c] for pl in pred_lists])
            if len(s):
                fb, fs = E.fuse(b, s, n)
                pb.append(fb); ps.append(fs); pc.append(np.full(len(fs), c))
        recs.append({**pred_lists[0][k], "pb": np.concatenate(pb).reshape(-1, 4) if pb else np.zeros((0, 4)),
                     "ps": np.concatenate(ps) if ps else np.zeros(0), "pc": np.concatenate(pc).astype(int) if pc else np.zeros(0, int)})
    return recs


def pr_curve(rows, idx, classes):
    out = {}
    for c in classes:
        n_gt = sum(rows[i][c][2] for i in idx)
        t = np.concatenate([rows[i][c][0] for i in idx]).astype(float)
        s = np.concatenate([rows[i][c][1] for i in idx])
        t = t[np.argsort(-s)]
        rc = np.concatenate([[0], np.cumsum(t) / max(n_gt, 1), [1]])
        pr = np.concatenate([[1], np.cumsum(t) / (np.arange(len(t)) + 1), [0]])
        pr = np.flip(np.maximum.accumulate(np.flip(pr)))
        grid = np.linspace(0, 1, 101)
        out[str(c)] = np.round(np.interp(grid, rc, pr), 4).tolist()
    return out


def main() -> int:
    ds, gpu = sys.argv[1], int(sys.argv[2])
    OUT.mkdir(parents=True, exist_ok=True)
    dst = OUT / f"{ds}.json"
    if dst.exists():
        sys.exit("이미 평가했다.")
    names = D.NAMES[ds]
    classes = list(range(len(names)))
    imgs = {p: D.load(ds, p) for p in ("val", "test")}
    groups = E.image_groups(ds, imgs["test"])
    rng = np.random.default_rng(E.BOOT_SEED)
    draws = [np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))]) for _ in range(E.BOOT)]
    everything = np.arange(len(imgs["test"]))
    preds = {}
    complexity = {}
    for tag, size in E.MODELS[ds].items():
        D.IMGSZ = size
        for s in SEEDS:
            m = YOLO(str(D.ROOT / "runs" / f"{ds}_{tag}_s{s}" / "weights" / "best.pt"))
            if s == 0:
                n_par = sum(p.numel() for p in m.model.parameters())
                gf = get_flops(m.model, size)
                complexity[tag] = {"imgsz": size, "params_M": round(n_par / 1e6, 2), "gflops": round(float(gf), 1) if gf else None}
            for part in ("val", "test"):
                preds[(tag, s, part)] = D.predict(m, ds, part, imgs[part], gpu)
        print(ds, "predicted", tag, flush=True)

    def evaluate(val_recs, test_recs):
        conf, _ = D.operating_conf(val_recs)
        op = E.at_conf(test_recs, conf)
        rows = E.per_image(test_recs, classes)
        boot = np.array([E.mean_ap(rows, d, classes) for d in draws])
        return {"map50": round(E.mean_ap(rows, everything, classes), 4), "conf_fixed_from_val": round(conf, 3),
                **{k: round(v, 4) for k, v in op.items()}, "ci95": [round(float(v), 3) for v in np.nanpercentile(boot, [2.5, 97.5])]}, boot, rows

    res = {"dataset": ds, "test_images": len(imgs["test"]), "test_groups": len(groups), "complexity": complexity,
           "single": {}, "locked_fusion": {}, "seed_ensemble": {}, "fusion_minus_single": {}, "pr_curves": {}}
    boots = {}
    for tag in E.MODELS[ds]:
        res["single"][tag] = {}
        for s in SEEDS:
            r, b, rows = evaluate(preds[(tag, s, "val")], preds[(tag, s, "test")])
            res["single"][tag][s], boots[(tag, s)] = r, b
            if s == 0:
                res["pr_curves"][f"single_{tag}_s0"] = pr_curve(rows, everything, classes)
    fname, ftags = E.LOCKED[ds][0], E.SETS[ds][E.LOCKED[ds][0]]
    res["locked_fusion"]["models"] = ftags
    fus_gf = sum(complexity[t]["gflops"] or 0 for t in ftags)
    res["complexity"]["locked_fusion"] = {"gflops": round(fus_gf, 1), "params_M": round(sum(complexity[t]["params_M"] for t in ftags), 2)}
    for s in SEEDS:
        v = fuse_recs([preds[(t, s, "val")] for t in ftags], classes)
        te = fuse_recs([preds[(t, s, "test")] for t in ftags], classes)
        r, b, rows = evaluate(v, te)
        res["locked_fusion"][s] = r
        if s == 0:
            res["pr_curves"]["locked_fusion_s0"] = pr_curve(rows, everything, classes)
        res["fusion_minus_single"][s] = {t: {"difference": round(r["map50"] - res["single"][t][s]["map50"], 4),
                                             "ci95": [round(float(x), 3) for x in np.nanpercentile(b - boots[(t, s)], [2.5, 97.5])]}
                                         for t in E.MODELS[ds]}
    val_map = {t: np.mean([E.mean_ap(E.per_image(preds[(t, s, "val")], classes), np.arange(len(imgs["val"])), classes) for s in SEEDS])
               for t in E.MODELS[ds]}
    best = max(val_map, key=val_map.get)
    res["best_single_on_val"] = {"tag": best, "val_map50_by_tag": {k: round(float(v), 4) for k, v in val_map.items()}}
    for tag in sorted({best, "baseline"}):
        v = fuse_recs([preds[(tag, s, "val")] for s in SEEDS], classes)
        te = fuse_recs([preds[(tag, s, "test")] for s in SEEDS], classes)
        r, b, rows = evaluate(v, te)
        r["gflops"] = round(3 * (complexity[tag]["gflops"] or 0), 1)
        r["minus_locked_fusion_by_seed"] = {s: round(r["map50"] - res["locked_fusion"][s]["map50"], 4) for s in SEEDS}
        res["seed_ensemble"][tag] = r
        res["pr_curves"][f"seed_ensemble_{tag}"] = pr_curve(rows, everything, classes)
    dst.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "pr_curves"}, ensure_ascii=False)[:3000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
