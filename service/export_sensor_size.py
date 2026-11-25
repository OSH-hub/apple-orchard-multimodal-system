"""서비스용 꽃 온도 모델과 과실 직경 모델을 내보낸다. 서버 ts 환경에서 실행한다.

꽃 온도: 학습 분할로 릿지와 잔차 LSTM(시드 3개)을 맞추고, 검증 분할의 오차와 자체 점검용 사례를 저장한다.
과실 직경: ECOPOM 특징표(ecopom_features.csv)에서 나무 P1로 맞춘 계수를 저장한다.

실행: python service/export_sensor_size.py
출력: ~/apple_p3/service_models/sensor_v1/, size_v1/
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge

ROOT = Path.home() / "apple_p3"
sys.path.insert(0, str(ROOT / "training"))
import train_lstm_flower as base  # noqa: E402
import train_lstm_flower_variants as var  # noqa: E402

OUT = ROOT / "service_models"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sensor() -> None:
    out = OUT / "sensor_v1"
    out.mkdir(parents=True, exist_ok=True)
    feat, flower, _, day_split = base.load()
    raw = pd.read_csv(base.SRC / "Weather_Station_Data.csv", sep=";")
    raw["t"] = pd.to_datetime(raw["Date"])
    raw = raw.set_index("t").sort_index()
    train_days = [d for d, s in day_split.items() if s == "train"]
    wtrain = feat[[t.strftime("%Y-%m-%d") in train_days for t in feat.index]]
    ytrain = flower[[base.split_of(t, day_split) == "train" for t in flower.index]]
    stats = {"w_mean": wtrain.mean().to_numpy(dtype=np.float32), "w_std": wtrain.std().replace(0, 1).to_numpy(dtype=np.float32),
             "y_mean": float(ytrain.mean()), "y_std": float(ytrain.std())}
    meta = {"version": "sensor_v1", "features": list(feat.columns), "weather_fields": base.WEATHER,
            "cloud_categories": [c[len("cloud_"):] for c in feat.columns if c.startswith("cloud_")],
            "window_hours": base.CONFIG["window_hours"], "w_mean": stats["w_mean"].tolist(), "w_std": stats["w_std"].tolist(),
            "y_mean": stats["y_mean"], "y_std": stats["y_std"], "hidden": 32, "seeds": base.CONFIG["seeds"],
            "trained_on": "apple_flower_micrometeorology 학습 분할(2018년)", "validated_on": "검증 분할(2019-05-23~05-30)", "tasks": {}}
    device = torch.device("cpu")
    selftest = []
    fdict = flower.to_dict()
    for task, horizon in base.CONFIG["horizons_hours"].items():
        rows, _ = base.build(feat, flower, day_split, horizon)
        hist = horizon > 0
        data = {s: base.tensors(rows[s], stats, hist) for s in ("train", "val")}
        flat = lambda x: x[:, -3:, :].reshape(len(x), -1)
        (xtr, ytr), (xva, yva) = data["train"], data["val"]
        alpha = min(base.CONFIG["ridge_alphas"], key=lambda a: np.abs(Ridge(alpha=a).fit(flat(xtr), ytr).predict(flat(xva)) - yva).mean())
        ridge = Ridge(alpha=alpha).fit(flat(xtr), ytr)
        ref_tr, ref_va = ridge.predict(flat(xtr)).astype(np.float32), ridge.predict(flat(xva)).astype(np.float32)
        d = ytr - ref_tr
        mu, sd = float(d.mean()), float(d.std())
        preds = []
        for seed in base.CONFIG["seeds"]:
            net, _ = var.fit(xtr, (d - mu) / sd, xva, yva, lambda z: ref_va + z * sd + mu, var.ARCH["h32"], seed, device)
            torch.save(net.state_dict(), out / f"{task}_lstm_s{seed}.pt")
            with torch.no_grad():
                preds.append(ref_va + net(torch.tensor(xva)).numpy() * sd + mu)
        pred = np.mean(preds, axis=0)
        np.savez(out / f"{task}_ridge.npz", coef=ridge.coef_.astype(np.float64), intercept=float(ridge.intercept_))
        meta["tasks"][task] = {"horizon_hours": horizon, "uses_flower_history": hist, "ridge_alpha": alpha,
                               "resid_mu": mu, "resid_sd": sd, "input_dim": int(xtr.shape[2]),
                               "val_mae": float(np.abs(pred - yva).mean()), "val_mae_ridge": float(np.abs(ref_va - yva).mean()),
                               "n_train": int(len(ytr)), "n_val": int(len(yva))}
        # 자체 점검 사례: 검증 표본 5개의 원시 입력과 기대 출력
        H = base.CONFIG["window_hours"]
        for i in np.linspace(0, len(rows["val"]) - 1, 5).astype(int):
            t = rows["val"][i][4]
            grid = [t.floor("h") - pd.Timedelta(hours=k) for k in range(H - 1, -1, -1)]
            weather = [{"time": g.isoformat(), **{c: (None if pd.isna(raw.loc[g, c]) else float(raw.loc[g, c])) for c in base.WEATHER},
                        "WindDir": float(raw.loc[g, "WindDir"]), "Cloud_Cover": str(raw.loc[g, "Cloud_Cover"])} for g in grid]
            flw = []
            if hist:
                for k in range(H - 1, -1, -1):
                    tt = t - pd.Timedelta(hours=k)
                    if tt in fdict:
                        flw.append({"time": tt.isoformat(), "value": float(fdict[tt])})
            selftest.append({"task": task, "observed_at": t.isoformat(), "weather": weather, "flower_temperature": flw,
                             "expected": float(pred[i]), "expected_ridge": float(ref_va[i])})
    (out / "selftest.json").write_text(json.dumps(selftest, ensure_ascii=False), encoding="utf-8")
    meta["files"] = {p.name: sha(p) for p in sorted(out.iterdir()) if p.name != "meta.json"}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("sensor", {k: (round(v["val_mae"], 3), round(v["val_mae_ridge"], 3)) for k, v in meta["tasks"].items()})


def size() -> None:
    out = OUT / "size_v1"
    out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(ROOT / "data" / "ecopom_features.csv", encoding="utf-8")))
    for r in rows:
        for k in ("w", "h", "z", "diameter_mm"):
            r[k] = float(r[k])
    tr = [r for r in rows if r["tree"] == "P1"]
    te = [r for r in rows if r["tree"] == "P2"]
    s = lambda r: max(r["w"], r["h"])
    X = lambda rs: np.array([[r["w"], r["h"], r["z"], r["w"] * r["z"], r["h"] * r["z"], s(r) * r["z"]] for r in rs])
    y = np.array([r["diameter_mm"] for r in tr])
    mean, std = X(tr).mean(0), X(tr).std(0)
    m = Ridge(alpha=1.0).fit((X(tr) - mean) / std, y)
    fusion_mae = float(np.abs(m.predict((X(te) - mean) / std) - np.array([r["diameter_mm"] for r in te])).mean())
    rgb = {}
    for d in sorted({r["distance"] for r in tr}):
        a = [r for r in tr if r["distance"] == d]
        A = np.c_[[s(r) for r in a], np.ones(len(a))]
        coef = np.linalg.lstsq(A, np.array([r["diameter_mm"] for r in a]), rcond=None)[0]
        b = [r for r in te if r["distance"] == d]
        rgb[d] = {"slope": float(coef[0]), "intercept": float(coef[1]),
                  "val_mae": float(np.abs(np.array([s(r) for r in b]) * coef[0] + coef[1] - np.array([r["diameter_mm"] for r in b])).mean())}
    meta = {"version": "size_v1", "trained_on": "ECOPOM 나무 P1의 수동 상자", "validated_on": "나무 P2",
            "fusion": {"inputs": ["w", "h", "z", "w*z", "h*z", "max(w,h)*z"], "mean": mean.tolist(), "std": std.tolist(),
                       "coef": m.coef_.tolist(), "intercept": float(m.intercept_), "val_mae_mm": fusion_mae},
            "rgb_by_distance": rgb, "n_train": len(tr), "n_val": len(te),
            "selftest": [{"w": r["w"], "h": r["h"], "z": r["z"],
                          "expected": float(m.predict(((X([r]) - mean) / std))[0])} for r in te[:5]]}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("size fusion val MAE", round(fusion_mae, 2), {k: round(v["val_mae"], 2) for k, v in rgb.items()})


if __name__ == "__main__":
    sensor()
    size()
