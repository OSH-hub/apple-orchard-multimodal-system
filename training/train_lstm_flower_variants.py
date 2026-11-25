"""꽃 온도 LSTM 개선 실험. 기준 스크립트(train_lstm_flower.py)의 자료·분할·과제를 그대로 쓴다.

바꾸는 것(검증 분할로만 고른다)
  정답 형태  abs    : 꽃 온도 자체(기준 모델과 같음)
             delta  : 단순 기준(추정은 최근 기온, 예측은 현재 꽃 온도)과의 차이
             resid  : 릿지 회귀 예측과의 차이
  구조       h32    : 은닉 32(기준 모델과 같음)
             h16reg : 은닉 16, 드롭아웃 0.2, 가중치 감쇠 1e-3

실행: python train_lstm_flower_variants.py <gpu 번호 또는 cpu> [--test]
  --test 는 검증에서 고른 조합 하나만 시험 분할에서 평가한다.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge
from torch import nn

import train_lstm_flower as base

OUT = base.ROOT / "runs" / "lstm_flower_variants"
ARCH = {"h32": {"hidden": 32, "dropout": 0.0, "wd": 0.0}, "h16reg": {"hidden": 16, "dropout": 0.2, "wd": 1e-3}}
TARGETS = ["abs", "delta", "resid"]
C = base.CONFIG["lstm"]


class Net(nn.Module):
    def __init__(self, d, hidden, dropout):
        super().__init__()
        self.lstm = nn.LSTM(d, hidden, 1, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(self.drop(out[:, -1])).squeeze(-1)


def fit(xtr, ztr, xva, yva, back, arch, seed, device):
    """z(표준화한 정답)를 학습하고, back(z) 로 꽃 온도로 되돌려 검증 MAE로 조기 종료한다."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = Net(xtr.shape[2], arch["hidden"], arch["dropout"]).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=C["lr"], weight_decay=arch["wd"])
    xt, zt, xv = (torch.tensor(a, device=device) for a in (xtr, ztr.astype(np.float32), xva))
    best, state, wait, g = 1e9, None, 0, torch.Generator().manual_seed(seed)
    for epoch in range(C["max_epochs"]):
        net.train()
        perm = torch.randperm(len(xt), generator=g).to(device)
        for i in range(0, len(perm), C["batch"]):
            idx = perm[i:i + C["batch"]]
            opt.zero_grad()
            nn.functional.mse_loss(net(xt[idx]), zt[idx]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            mae = float(np.abs(back(net(xv).cpu().numpy()) - yva).mean())
        if mae < best - 1e-4:
            best, wait, state = mae, 0, {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
            if wait >= C["patience"]:
                break
    net.load_state_dict(state)
    net.eval()
    return net, epoch + 1


def main() -> int:
    dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    device = torch.device("cpu" if dev == "cpu" else f"cuda:{dev}")
    test = "--test" in sys.argv
    OUT.mkdir(parents=True, exist_ok=True)
    feat, flower, _, day_split = base.load()
    train_days = [d for d, s in day_split.items() if s == "train"]
    wtrain = feat[[t.strftime("%Y-%m-%d") in train_days for t in feat.index]]
    ytrain = flower[[base.split_of(t, day_split) == "train" for t in flower.index]]
    stats = {"w_mean": wtrain.mean().to_numpy(dtype=np.float32), "w_std": wtrain.std().replace(0, 1).to_numpy(dtype=np.float32),
             "y_mean": float(ytrain.mean()), "y_std": float(ytrain.std())}
    temp_col = list(feat.columns).index("Mean_Temperature")
    chosen = json.loads((OUT / "summary_val.json").read_text(encoding="utf-8"))["selected"] if test else None
    report = {"arch": ARCH, "targets": TARGETS, "seeds": base.CONFIG["seeds"], "tasks": {}, "selected": {}}
    for task, horizon in base.CONFIG["horizons_hours"].items():
        rows, _ = base.build(feat, flower, day_split, horizon)
        hist = horizon > 0
        data = {s: base.tensors(rows[s], stats, hist) for s in rows}
        flat = lambda x: x[:, -3:, :].reshape(len(x), -1)
        xtr, ytr = data["train"]
        xva, yva = data["val"]
        alpha = min(base.CONFIG["ridge_alphas"],
                    key=lambda a: np.abs(Ridge(alpha=a).fit(flat(xtr), ytr).predict(flat(xva)) - yva).mean())
        ridge = Ridge(alpha=alpha).fit(flat(xtr), ytr)

        def simple(s):
            if hist:
                return np.array([r[6] for r in rows[s]], dtype=np.float32)
            return data[s][0][:, -1, temp_col] * stats["w_std"][temp_col] + stats["w_mean"][temp_col]

        ref = {"abs": {s: np.zeros(len(rows[s]), dtype=np.float32) for s in rows},
               "delta": {s: simple(s) for s in rows},
               "resid": {s: ridge.predict(flat(data[s][0])).astype(np.float32) for s in rows}}
        res = {}
        combos = [(t, a) for t in TARGETS for a in ARCH]
        if test:
            combos = [tuple(chosen[task].split("+"))]
        for tgt, arch in combos:
            d = ytr - ref[tgt]["train"]
            mu, sd = float(d.mean()), float(d.std())
            preds = {"val": [], "test": []}
            epochs = []
            for seed in base.CONFIG["seeds"]:
                net, ep = fit(xtr, (d - mu) / sd, xva, yva, lambda z: ref[tgt]["val"] + z * sd + mu, ARCH[arch], seed, device)
                epochs.append(ep)
                for s in (["val", "test"] if test else ["val"]):
                    with torch.no_grad():
                        z = net(torch.tensor(data[s][0], device=device)).cpu().numpy()
                    preds[s].append(ref[tgt][s] + z * sd + mu)
            entry = {"epochs": epochs}
            for s in (["val", "test"] if test else ["val"]):
                y = data[s][1]
                days = [r[4].date().isoformat() for r in rows[s]]
                entry[s] = {"per_seed_mae": [float(np.abs(p - y).mean()) for p in preds[s]],
                            **base.metrics(np.mean(preds[s], axis=0), y, days, np.random.default_rng(0))}
            res[f"{tgt}+{arch}"] = entry
        report["tasks"][task] = res
        # 선택 기준: 시드별 검증 MAE의 평균이 가장 작은 조합
        report["selected"][task] = min(res, key=lambda k: np.mean(res[k]["val"]["per_seed_mae"]))
        print(task, "ridge alpha", alpha)
        for k, v in res.items():
            line = f"  {k:14s} val MAE {v['val']['mae']:.3f} (시드 평균 {np.mean(v['val']['per_seed_mae']):.3f}) bias {v['val']['bias']:+.2f}"
            if test:
                line += f" | test MAE {v['test']['mae']:.3f}"
            print(line, "<- 선택" if k == report["selected"][task] else "")
    name = "summary_test.json" if test else "summary_val.json"
    (OUT / name).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
