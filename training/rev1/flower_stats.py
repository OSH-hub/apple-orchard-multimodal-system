from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import train_lstm_flower as base
import train_lstm_flower_variants as var

OUT = base.ROOT / "runs" / "rev1_flower"
B = 2000


def paired(a, b, y, days, rng):
    ea, eb = np.abs(a - y), np.abs(b - y)
    by = {}
    for x1, x2, d in zip(ea, eb, days):
        by.setdefault(d, []).append((x1, x2))
    keys = sorted(by)
    arr = {k: np.array(v) for k, v in by.items()}
    boots = []
    for _ in range(B):
        pick = np.concatenate([arr[keys[i]] for i in rng.choice(len(keys), len(keys), replace=True)])
        boots.append(pick[:, 0].mean() - pick[:, 1].mean())
    return {"diff": float(ea.mean() - eb.mean()), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "days_a_better": int(sum(arr[k][:, 0].mean() < arr[k][:, 1].mean() for k in keys)), "days": len(keys)}


def summary_feats(x, flatx):
    return np.concatenate([flatx, x.mean(1), x.min(1), x.max(1)], axis=1)


def main() -> int:
    dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    device = torch.device("cpu" if dev == "cpu" else f"cuda:{dev}")
    OUT.mkdir(parents=True, exist_ok=True)
    feat, flower, _, day_split = base.load()
    train_days = [d for d, s in day_split.items() if s == "train"]
    wtrain = feat[[t.strftime("%Y-%m-%d") in train_days for t in feat.index]]
    ytrain = flower[[base.split_of(t, day_split) == "train" for t in flower.index]]
    stats = {"w_mean": wtrain.mean().to_numpy(dtype=np.float32), "w_std": wtrain.std().replace(0, 1).to_numpy(dtype=np.float32),
             "y_mean": float(ytrain.mean()), "y_std": float(ytrain.std())}
    temp_col = list(feat.columns).index("Mean_Temperature")
    sol_col = list(feat.columns).index("Solar_Radiation")
    report = {"tasks": {}}
    for task, horizon in base.CONFIG["horizons_hours"].items():
        rows, _ = base.build(feat, flower, day_split, horizon)
        hist = horizon > 0
        data = {s: base.tensors(rows[s], stats, hist) for s in rows}
        flat = lambda x: x[:, -3:, :].reshape(len(x), -1)
        xtr, ytr = data["train"]
        xva, yva = data["val"]
        xte, yte = data["test"]
        alpha = min(base.CONFIG["ridge_alphas"],
                    key=lambda a: np.abs(Ridge(alpha=a).fit(flat(xtr), ytr).predict(flat(xva)) - yva).mean())
        ridge = Ridge(alpha=alpha).fit(flat(xtr), ytr)
        P = {}
        if hist:
            P["naive"] = np.array([r[6] for r in rows["test"]], dtype=np.float32)
        else:
            P["naive"] = xte[:, -1, temp_col] * stats["w_std"][temp_col] + stats["w_mean"][temp_col]
        P["ridge"] = ridge.predict(flat(xte))
        ref = {s: ridge.predict(flat(data[s][0])).astype(np.float32) for s in ("train", "val", "test")}
        d = ytr - ref["train"]
        mu, sd = float(d.mean()), float(d.std())
        preds = []
        for seed in base.CONFIG["seeds"]:
            net, _ = var.fit(xtr, (d - mu) / sd, xva, yva, lambda z: ref["val"] + z * sd + mu, var.ARCH["h32"], seed, device)
            with torch.no_grad():
                z = net(torch.tensor(xte, device=device)).cpu().numpy()
            preds.append(ref["test"] + z * sd + mu)
        P["ridge_residual_lstm"] = np.mean(preds, axis=0)
        ftr, fva, fte = (summary_feats(x, flat(x)) for x in (xtr, xva, xte))
        best = min((100, 300, 1000), key=lambda n: np.abs(
            HistGradientBoostingRegressor(max_iter=n, random_state=0).fit(ftr, ytr).predict(fva) - yva).mean())
        P["gbm"] = HistGradientBoostingRegressor(max_iter=best, random_state=0).fit(ftr, ytr).predict(fte)
        days = [r[4].date().isoformat() for r in rows["test"]]
        target_hours = [(r[4] + pd.Timedelta(hours=horizon)).floor("h") for r in rows["test"]]
        solar = feat["Solar_Radiation"].reindex(target_hours).to_numpy(dtype=float)
        assert not np.isnan(solar).any(), "대상 시각의 일사량이 없는 표본이 있다"
        if horizon == 0:
            assert np.allclose(solar, [r[0][-1, sol_col] for r in rows["test"]]), "nowcast 주야 구분이 입력 마지막 행과 다르다"
        day_mask = solar > 0
        rng = np.random.default_rng(0)
        res = {"ridge_alpha": alpha, "gbm_iterations": best, "n": int(len(yte)), "day_samples": int(day_mask.sum()),
               "night_samples": int((~day_mask).sum()), "models": {}, "paired": {}}
        for k, p in P.items():
            e = np.abs(p - yte)
            res["models"][k] = {"mae": float(e.mean()), "mae_day": float(e[day_mask].mean()), "mae_night": float(e[~day_mask].mean()),
                                **{kk: v for kk, v in base.metrics(p, yte, days, np.random.default_rng(0)).items() if kk != "n"}}
        for other in ("naive", "ridge", "gbm"):
            res["paired"][f"ridge_residual_lstm-{other}"] = paired(P["ridge_residual_lstm"], P[other], yte, days, rng)
            for name, m in (("day", day_mask), ("night", ~day_mask)):
                res["paired"][f"ridge_residual_lstm-{other}_{name}"] = paired(
                    P["ridge_residual_lstm"][m], P[other][m], yte[m], [dd for dd, k in zip(days, m) if k], rng)
        report["tasks"][task] = res
        pd.DataFrame({"time": [r[4] for r in rows["test"]], "y": yte, "solar": solar, **P}).to_csv(
            OUT / f"test_predictions_{task}.csv", index=False)
        print(task, json.dumps(res["models"], ensure_ascii=False))
    (OUT / "flower_stats.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
