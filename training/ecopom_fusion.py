"""ECOPOM RGB·깊이 융합: 과실 직경과 직경 변화. 설계는 docs/융합비교_설계.md 8절(오차 계산 전 고정).

이 PC에서 실행한다(NAS의 원본 zip을 읽기만 한다).
실행: python training/ecopom_fusion.py
출력: results/fusion_20261123/ecopom_features.csv, ecopom_summary.json
"""
from __future__ import annotations

import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT = Path(__file__).resolve().parents[1]
SRC = Path(r"RAW_DATA_ROOT\additional_growth\ecopom_growth_10687504")
OUT = PROJECT / "results" / "fusion_20261123"
MODELS = ["rgb", "rgb_dist", "depth", "geo_fusion", "learned_fusion"]
BEST_SINGLE = "rgb_dist"
BOOT = 2000
MIN_VALID = 20
MIN_CHANGE_MM = 2.0


def features() -> list[dict]:
    cache = OUT / "ecopom_features.csv"
    if cache.exists():
        rows = list(csv.DictReader(open(cache, encoding="utf-8")))
        for r in rows:
            for k in ("w", "h", "z", "diameter_mm", "valid_px"):
                r[k] = float(r[k]) if r[k] != "" else None
        return rows
    keys = [k for k in json.load(open(SRC / "manual_reference_key_manifest.json", encoding="utf-8"))
            if k.get("diameter_mm") is not None and k["fruit_id"]]
    by_path = {}
    for k in keys:
        by_path.setdefault(k["annotation_path"], []).append(k)
    split = {r["annotation"]: r["split_temporal"] for r in
             csv.DictReader(open(PROJECT / "splits" / "ecopom_rgbd_growth.csv", encoding="utf-8"))}
    rows = []
    with zipfile.ZipFile(SRC / "OpenAcces_RGBD_apple_dataset-v1.1.0.zip") as z:
        for path, ks in sorted(by_path.items()):
            ann = {o["id"]: o for o in json.loads(z.read(path))["objects"]}
            depth = np.load(io.BytesIO(z.read(path.replace(".json", ".npy"))))
            parts = path.split("/")
            for k in ks:
                (x1, y1), (x2, y2) = ann[k["object_id"]]["points"]["exterior"]
                x1, x2, y1, y2 = min(x1, x2), max(x1, x2), min(y1, y2), max(y1, y2)
                w, h = x2 - x1, y2 - y1
                c = depth[y1 + h // 4:y2 - h // 4, x1 + w // 4:x2 - w // 4]
                c = c[c > 0]
                rows.append({"annotation": path.split("/", 1)[1], "distance": parts[-4], "view": parts[-3], "date": k["date"],
                             "tree": "P" + k["plant"], "fruit": k["fruit_id"], "object_id": k["object_id"],
                             "w": float(w), "h": float(h), "valid_px": float(c.size),
                             "z": float(np.median(c)) if c.size >= MIN_VALID else None,
                             "diameter_mm": float(k["diameter_mm"]), "split_temporal": split[path.split("/", 1)[1]]})
    OUT.mkdir(parents=True, exist_ok=True)
    with open(cache, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return rows


def predict(train, test):
    def col(rows, f):
        return np.array([f(r) for r in rows])
    s = lambda r: max(r["w"], r["h"])
    ytr = col(train, lambda r: r["diameter_mm"])
    out = {}
    out["rgb"] = LinearRegression().fit(col(train, s)[:, None], ytr).predict(col(test, s)[:, None])
    p = np.zeros(len(test))
    for d in sorted({r["distance"] for r in train}):
        a = [i for i, r in enumerate(train) if r["distance"] == d]
        b = [i for i, r in enumerate(test) if r["distance"] == d]
        if b:
            m = LinearRegression().fit(col(train, s)[a, None], ytr[a])
            p[b] = m.predict(col(test, s)[b, None])
    out["rgb_dist"] = p
    out["depth"] = LinearRegression().fit(col(train, lambda r: r["z"])[:, None], ytr).predict(col(test, lambda r: r["z"])[:, None])
    g = lambda r: s(r) * r["z"]
    out["geo_fusion"] = LinearRegression().fit(col(train, g)[:, None], ytr).predict(col(test, g)[:, None])
    X = lambda rows: np.array([[r["w"], r["h"], r["z"], r["w"] * r["z"], r["h"] * r["z"], g(r)] for r in rows])
    out["learned_fusion"] = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(X(train), ytr).predict(X(test))
    return out


def growth_pairs(rows, pred, key):
    """같은 과실·같은 묶음(key)에서 이웃한 촬영일 쌍의 (실제 변화, 예측 변화, 과실)."""
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault((r["tree"], r["fruit"]) + key(r), []).append(i)
    pairs = []
    for g, idx in groups.items():
        idx.sort(key=lambda i: rows[i]["date"])
        for a, b in zip(idx, idx[1:]):
            if rows[a]["date"] != rows[b]["date"]:
                pairs.append((rows[b]["diameter_mm"] - rows[a]["diameter_mm"], pred[b] - pred[a], g[:2]))
    return pairs


def evaluate(rows, preds):
    """관측 단위와 과실·날짜 중앙값 단위의 지표, 과실 단위 재표집."""
    y = np.array([r["diameter_mm"] for r in rows])
    fruit = [(r["tree"], r["fruit"]) for r in rows]
    fruits = sorted(set(fruit))
    fidx = {f: [i for i, x in enumerate(fruit) if x == f] for f in fruits}
    rng = np.random.default_rng(0)
    draws = [rng.integers(0, len(fruits), len(fruits)) for _ in range(BOOT)]
    res, boot_mae = {}, {}
    for m in MODELS:
        p = preds[m]
        ae = np.abs(p - y)
        b = np.array([np.concatenate([ae[fidx[fruits[j]]] for j in d]).mean() for d in draws])
        boot_mae[m] = b
        pairs = growth_pairs(rows, p, lambda r: (r["distance"], r["view"]))
        dt, dp = np.array([q[0] for q in pairs]), np.array([q[1] for q in pairs])
        big = np.abs(dt) >= MIN_CHANGE_MM
        # 과실·날짜별 시점 중앙값
        fd = {}
        for i, r in enumerate(rows):
            fd.setdefault((r["tree"], r["fruit"], r["date"]), []).append(i)
        agg_rows = [{"tree": k[0], "fruit": k[1], "date": k[2], "diameter_mm": y[v[0]]} for k, v in sorted(fd.items())]
        agg_pred = np.array([np.median(p[v]) for k, v in sorted(fd.items())])
        agg_y = np.array([r["diameter_mm"] for r in agg_rows])
        ap = growth_pairs(agg_rows, agg_pred, lambda r: ())
        at, apd = np.array([q[0] for q in ap]), np.array([q[1] for q in ap])
        abig = np.abs(at) >= MIN_CHANGE_MM
        res[m] = {
            "n": int(len(y)), "fruits": len(fruits),
            "diameter_mae_mm": float(ae.mean()), "diameter_mae_ci95": np.percentile(b, [2.5, 97.5]).tolist(),
            "diameter_mape_pct": float((ae / y).mean() * 100), "bias_mm": float((p - y).mean()),
            "change_pairs": int(len(pairs)), "change_mae_mm": float(np.abs(dp - dt).mean()),
            "change_pairs_ge_2mm": int(big.sum()), "change_mape_pct": float((np.abs(dp - dt)[big] / np.abs(dt)[big]).mean() * 100),
            "by_fruit_date_median": {
                "n": int(len(agg_y)), "diameter_mae_mm": float(np.abs(agg_pred - agg_y).mean()),
                "diameter_mape_pct": float((np.abs(agg_pred - agg_y) / agg_y).mean() * 100),
                "change_pairs": int(len(ap)), "change_mae_mm": float(np.abs(apd - at).mean()),
                "change_pairs_ge_2mm": int(abig.sum()),
                "change_mape_pct": float((np.abs(apd - at)[abig] / np.abs(at)[abig]).mean() * 100)},
        }
    diffs = {}
    for m in ("geo_fusion", "learned_fusion", "rgb", "depth"):
        d = boot_mae[m] - boot_mae[BEST_SINGLE]
        diffs[f"{m}-{BEST_SINGLE}"] = {"mae_diff_mm": res[m]["diameter_mae_mm"] - res[BEST_SINGLE]["diameter_mae_mm"],
                                       "ci95": np.percentile(d, [2.5, 97.5]).tolist(), "p_boot_ge_0": float((d >= 0).mean())}
    return {"models": res, "paired_mae_differences": diffs}


def main() -> int:
    rows = features()
    usable = [r for r in rows if r["z"] is not None]
    report = {"design": "docs/융합비교_설계.md 8절", "linked_boxes": len(rows), "common_sample": len(usable),
              "excluded_no_valid_depth": len(rows) - len(usable),
              "fruits": len({(r["tree"], r["fruit"]) for r in usable}), "dates": len({r["date"] for r in usable}),
              "protocols": {}}
    # (가) 나무 제외 2겹
    test_rows, preds = [], {m: [] for m in MODELS}
    for t in ("P1", "P2"):
        tr, te = [r for r in usable if r["tree"] != t], [r for r in usable if r["tree"] == t]
        p = predict(tr, te)
        test_rows += te
        for m in MODELS:
            preds[m].append(p[m])
    report["protocols"]["tree_excluded_2fold"] = evaluate(test_rows, {m: np.concatenate(v) for m, v in preds.items()})
    # (나) 시간 전방
    tr = [r for r in usable if r["split_temporal"] == "train"]
    te = [r for r in usable if r["split_temporal"] == "test"]
    report["protocols"]["temporal_forward"] = {"n_train": len(tr), **evaluate(te, predict(tr, te))}
    (OUT / "ecopom_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("연결 상자", report["linked_boxes"], "공통 표본", report["common_sample"], "깊이 없음 제외", report["excluded_no_valid_depth"])
    for name, r in report["protocols"].items():
        print("==", name)
        for m in MODELS:
            v = r["models"][m]
            a = v["by_fruit_date_median"]
            print(f"  {m:15s} 직경 MAE {v['diameter_mae_mm']:5.2f} mm [{v['diameter_mae_ci95'][0]:.2f}, {v['diameter_mae_ci95'][1]:.2f}] "
                  f"MAPE {v['diameter_mape_pct']:5.1f}% | 변화 MAE {v['change_mae_mm']:.2f} mm MAPE {v['change_mape_pct']:.0f}% (쌍 {v['change_pairs_ge_2mm']}) "
                  f"| 중앙값 집계: 직경 MAPE {a['diameter_mape_pct']:.1f}% 변화 MAPE {a['change_mape_pct']:.0f}%")
        for k, d in r["paired_mae_differences"].items():
            print(f"  {k:26s} {d['mae_diff_mm']:+.2f} mm [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
