"""꽃 온도 센서 시계열 기준 모델: 단순 기준, 릿지 회귀, LSTM. 서버에서 실행한다.

자료: apple_flower_micrometeorology (기상대 1시간 간격, 열전대 5분 간격)
분할: splits/apple_flower_micrometeorology.csv (2018 학습, 2019-05-31 앞 검증, 그날부터 시험)

과제(학습 전에 고정)
  nowcast : 시각 t까지의 기상 24시간으로 t의 꽃 온도를 추정
  fc1h    : 기상 24시간 + 과거 꽃 온도로 t+1시간의 꽃 온도를 예측
  fc3h    : 같은 입력으로 t+3시간의 꽃 온도를 예측
꽃 온도 = 그 시각에 값이 있는 열전대 Temp_C_Avg 채널의 평균.

규칙
  - 입력은 예측 시각 t 이전에 기록된 값만 쓴다(기상 기록은 시각 <= t 인 행).
  - 입력창(24시간)과 정답 시각이 모두 같은 분할 안에 있는 표본만 쓴다.
  - 표준화와 릿지 계수는 학습 분할에서만 맞춘다. 릿지 alpha와 LSTM 조기 종료는 검증 분할로 정한다.
  - 시험 분할은 --test 를 줄 때만 평가한다.

실행: python train_lstm_flower.py <gpu 번호 또는 cpu> [--test]
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from torch import nn

ROOT = Path.home() / "apple_p3"
SRC = ROOT / "data" / "flower_micrometeorology"
OUT = ROOT / "runs" / "lstm_flower_baseline"
CONFIG = {
    "window_hours": 24, "horizons_hours": {"nowcast": 0, "fc1h": 1, "fc3h": 3},
    "lstm": {"hidden": 32, "layers": 1, "lr": 1e-3, "batch": 64, "max_epochs": 200, "patience": 20},
    "ridge_alphas": [0.1, 1.0, 10.0, 100.0], "seeds": [0, 1, 2], "bootstrap": 2000,
}
WEATHER = ["Max_Temperature", "Min_Temperature", "Mean_Temperature", "Relative_Humidity", "Precipitation",
           "Solar_Radiation", "Wind", "Artificial_Solar_Radiation"]


def load():
    day_split = {}
    for r in csv.DictReader(open(ROOT / "splits" / "apple_flower_micrometeorology.csv", encoding="utf-8")):
        day_split[r["date"]] = r["split"]
    w = pd.read_csv(SRC / "Weather_Station_Data.csv", sep=";")
    w["t"] = pd.to_datetime(w["Date"])
    w = w.set_index("t").sort_index()
    feat = w[WEATHER].astype(float).copy()
    rad = np.deg2rad(w["WindDir"].astype(float))
    feat["wind_sin"], feat["wind_cos"] = np.sin(rad), np.cos(rad)
    hour = w.index.hour + w.index.minute / 60
    feat["hour_sin"], feat["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    for c in sorted(w["Cloud_Cover"].dropna().unique()):
        feat[f"cloud_{c}"] = (w["Cloud_Cover"] == c).astype(float)
    tc = pd.read_csv(SRC / "Thermocouple_Data.csv", sep=";")
    tc["t"] = pd.to_datetime(tc["Date"])
    tc = tc.set_index("t").sort_index()
    avg = tc[[c for c in tc.columns if c.startswith("Temp_C_Avg")]]
    flower = avg.mean(axis=1, skipna=True).dropna()
    channels = avg.notna().sum(axis=1)
    return feat, flower, channels, day_split


def split_of(t, day_split):
    return day_split.get(t.strftime("%Y-%m-%d"))


def build(feat, flower, day_split, horizon):
    """표본: (기상 시퀀스, 꽃 온도 이력, 이력 마스크, 정답, 분할, 시각, 마지막 기온)."""
    H = CONFIG["window_hours"]
    fdict = flower.to_dict()
    rows = {"train": [], "val": [], "test": []}
    dropped = {"no_target": 0, "window_crosses_split": 0, "weather_missing": 0}
    for t in flower.index:
        s = split_of(t, day_split)
        if s is None:
            continue
        tt = t + pd.Timedelta(hours=horizon)
        if tt not in fdict or split_of(tt, day_split) != s:
            dropped["no_target"] += 1
            continue
        if split_of(t - pd.Timedelta(hours=H - 1), day_split) != s:
            dropped["window_crosses_split"] += 1
            continue
        grid = [t.floor("h") - pd.Timedelta(hours=k) for k in range(H - 1, -1, -1)]
        if any(g not in feat.index for g in grid):
            dropped["weather_missing"] += 1
            continue
        wx = feat.loc[grid].to_numpy(dtype=np.float32)
        hist = [fdict.get(t - pd.Timedelta(hours=k)) for k in range(H - 1, -1, -1)]
        mask = np.array([h is not None for h in hist], dtype=np.float32)
        hv = np.array([h if h is not None else 0.0 for h in hist], dtype=np.float32)
        frac = np.float32((t - t.floor("h")).total_seconds() / 3600)
        rows[s].append((wx, hv, mask, np.float32(fdict[tt]), t, frac, np.float32(fdict[t])))
    return rows, dropped


def tensors(rows, stats, use_history):
    wx = np.stack([r[0] for r in rows])
    wx = np.nan_to_num((wx - stats["w_mean"]) / stats["w_std"])
    frac = np.stack([np.full((wx.shape[1], 1), r[5], dtype=np.float32) for r in rows])
    parts = [wx, frac]
    if use_history:
        hv = np.stack([r[1] for r in rows])
        m = np.stack([r[2] for r in rows])
        parts += [(((hv - stats["y_mean"]) / stats["y_std"]) * m)[..., None], m[..., None]]
    x = np.concatenate(parts, axis=2).astype(np.float32)
    y = np.array([r[3] for r in rows], dtype=np.float32)
    return x, y


class Net(nn.Module):
    def __init__(self, d):
        super().__init__()
        c = CONFIG["lstm"]
        self.lstm = nn.LSTM(d, c["hidden"], c["layers"], batch_first=True)
        self.head = nn.Linear(c["hidden"], 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)


def fit_lstm(xtr, ytr, xva, yva, stats, seed, device):
    c = CONFIG["lstm"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = Net(xtr.shape[2]).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=c["lr"])
    xt, yt = torch.tensor(xtr, device=device), torch.tensor((ytr - stats["y_mean"]) / stats["y_std"], device=device)
    xv = torch.tensor(xva, device=device)
    best, best_state, wait, g = 1e9, None, 0, torch.Generator(device="cpu").manual_seed(seed)
    for epoch in range(c["max_epochs"]):
        net.train()
        perm = torch.randperm(len(xt), generator=g).to(device)
        for i in range(0, len(perm), c["batch"]):
            idx = perm[i:i + c["batch"]]
            opt.zero_grad()
            nn.functional.mse_loss(net(xt[idx]), yt[idx]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            pv = net(xv).cpu().numpy() * stats["y_std"] + stats["y_mean"]
        mae = float(np.abs(pv - yva).mean())
        if mae < best - 1e-4:
            best, wait, best_state = mae, 0, {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
            if wait >= c["patience"]:
                break
    net.load_state_dict(best_state)
    return net, epoch + 1


def predict(net, x, stats, device):
    net.eval()
    with torch.no_grad():
        return net(torch.tensor(x, device=device)).cpu().numpy() * stats["y_std"] + stats["y_mean"]


def metrics(pred, y, days, rng):
    err = pred - y
    out = {"n": int(len(y)), "days": int(len(set(days))), "mae": float(np.abs(err).mean()),
           "rmse": float(np.sqrt((err ** 2).mean())), "bias": float(err.mean())}
    # 관측일 단위 재표집(같은 날의 5분 간격 표본은 독립이 아니다)
    by = {}
    for e, d in zip(np.abs(err), days):
        by.setdefault(d, []).append(e)
    keys = sorted(by)
    boots = []
    for _ in range(CONFIG["bootstrap"]):
        pick = rng.choice(len(keys), len(keys), replace=True)
        boots.append(np.concatenate([by[keys[i]] for i in pick]).mean())
    out["mae_ci95_day_bootstrap"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    return out


def main() -> int:
    dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    device = torch.device("cpu" if dev == "cpu" else f"cuda:{dev}")
    eval_splits = ["val"] + (["test"] if "--test" in sys.argv else [])
    OUT.mkdir(parents=True, exist_ok=True)
    feat, flower, channels, day_split = load()
    train_days = [d for d, s in day_split.items() if s == "train"]
    wtrain = feat[[t.strftime("%Y-%m-%d") in train_days for t in feat.index]]
    ytrain = flower[[split_of(t, day_split) == "train" for t in flower.index]]
    stats = {"w_mean": wtrain.mean().to_numpy(dtype=np.float32), "w_std": wtrain.std().replace(0, 1).to_numpy(dtype=np.float32),
             "y_mean": float(ytrain.mean()), "y_std": float(ytrain.std())}
    temp_col = list(feat.columns).index("Mean_Temperature")
    report = {"config": CONFIG, "splits_evaluated": eval_splits, "features": list(feat.columns),
              "flower_temperature": "값이 있는 열전대 Temp_C_Avg 채널의 평균",
              "channels_available": {str(y): {"min": int(channels[channels.index.year == y].min()),
                                               "max": int(channels[channels.index.year == y].max())} for y in (2018, 2019)},
              "tasks": {}}
    for task, horizon in CONFIG["horizons_hours"].items():
        rows, dropped = build(feat, flower, day_split, horizon)
        use_hist = horizon > 0
        data = {s: tensors(rows[s], stats, use_hist) for s in rows}
        res = {"samples": {s: len(rows[s]) for s in rows}, "days": {s: len({r[4].date() for r in rows[s]}) for s in rows},
               "dropped": dropped, "sequence": "기상 24시간(1시간 간격)" + (" + 꽃 온도 24시간 이력과 마스크" if use_hist else ""),
               "models": {}}
        xtr, ytr = data["train"]
        xva, yva = data["val"]
        flat = lambda x: x[:, -3:, :].reshape(len(x), -1)  # 릿지: 마지막 3시간의 입력
        alpha = min(CONFIG["ridge_alphas"],
                    key=lambda a: np.abs(Ridge(alpha=a).fit(flat(xtr), ytr).predict(flat(xva)) - yva).mean())
        ridge = Ridge(alpha=alpha).fit(flat(xtr), ytr)
        nets = [fit_lstm(xtr, ytr, xva, yva, stats, s, device) for s in CONFIG["seeds"]]
        for s in eval_splits:
            x, y = data[s]
            days = [r[4].date().isoformat() for r in rows[s]]
            rng = np.random.default_rng(0)
            if use_hist:
                simple, simple_name = np.array([r[6] for r in rows[s]]), "persistence(현재 꽃 온도)"
            else:
                simple = x[:, -1, temp_col] * stats["w_std"][temp_col] + stats["w_mean"][temp_col]
                simple_name = "air_temperature(최근 1시간 평균 기온)"
            m = res["models"].setdefault(s, {})
            m["simple"] = {"name": simple_name, **metrics(simple, y, days, rng)}
            m["ridge"] = {"alpha": alpha, **metrics(ridge.predict(flat(x)), y, days, rng)}
            preds = [predict(n, x, stats, device) for n, _ in nets]
            m["lstm"] = {"per_seed_mae": [float(np.abs(p - y).mean()) for p in preds],
                         "epochs": [e for _, e in nets], **metrics(np.mean(preds, axis=0), y, days, rng),
                         "note": "지표는 시드 3개 예측 평균의 값"}
        report["tasks"][task] = res
        for i, (n, _) in enumerate(nets):
            torch.save(n.state_dict(), OUT / f"{task}_lstm_s{CONFIG['seeds'][i]}.pt")
    name = "summary_test.json" if "--test" in sys.argv else "summary_val.json"
    (OUT / name).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for task, r in report["tasks"].items():
        print(task, r["samples"], r["days"], r["dropped"])
        for s, ms in r["models"].items():
            for k, v in ms.items():
                print(f"  {s:4s} {k:7s} MAE {v['mae']:.3f} [{v['mae_ci95_day_bootstrap'][0]:.3f}, {v['mae_ci95_day_bootstrap'][1]:.3f}] RMSE {v['rmse']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
