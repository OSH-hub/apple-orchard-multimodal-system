"""장수 영상·센서 융합 비교. 설계는 docs/융합비교_설계.md (실행 전 고정). 서버 ts 환경에서 실행한다.

실행: python fusion_jangsu.py
출력: ~/apple_p3/runs/fusion_jangsu/summary.json, predictions_{farm,random}.csv
"""
from __future__ import annotations

import csv
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
ROOT = Path.home() / "apple_p3"
OUT = ROOT / "runs" / "fusion_jangsu"
SEED = "P3-split-lock-20261123"
SENSORS = ["soil_ec", "soil_t", "soil_h", "soil_p", "temp", "hum", "sun"]
GRADES = ["A", "B", "C"]
C_GRID = [0.01, 0.1, 1.0]
W_GRID = [0.0, 0.25, 0.5, 1.0, 2.0]
MLP_SEEDS = [0, 1, 2]
BOOT = 2000
MODELS = ["image", "sensor", "sensor_gbm", "calendar", "early_lr", "early_mlp", "late"]


def mf1(y, p):
    return f1_score(y, p.argmax(1), average="macro", labels=[0, 1, 2])


def fit_lr(xtr, ytr, xva, yva):
    """검증 macro-F1이 가장 높은 C의 로지스틱 회귀."""
    best = None
    for c in C_GRID:
        m = LogisticRegression(C=c, max_iter=500).fit(xtr, ytr)
        s = mf1(yva, m.predict_proba(xva))
        if best is None or s > best[0]:
            best = (s, c, m)
    return best[2], best[1]


def run_protocol(name, fold, emb, sens, doy, y, farm):
    n = len(y)
    pred = {m: np.zeros((n, 3)) for m in MODELS}
    chosen = []
    for k in range(5):
        te, va = fold == k, fold == (k + 1) % 5
        tr = ~te & ~va
        sc = StandardScaler().fit(emb[tr])
        pca = PCA(256, random_state=0).fit(sc.transform(emb[tr]))
        img = lambda idx: pca.transform(sc.transform(emb[idx]))
        zs = StandardScaler().fit(sens[tr])
        sen = lambda idx: zs.transform(sens[idx])
        zi = StandardScaler().fit(img(tr))
        both = lambda idx: np.hstack([zi.transform(img(idx)), sen(idx)])
        zc = StandardScaler().fit(np.c_[doy[tr], doy[tr] ** 2])
        cal = lambda idx: zc.transform(np.c_[doy[idx], doy[idx] ** 2])
        info = {"fold": k, "n_train": int(tr.sum()), "n_val": int(va.sum()), "n_test": int(te.sum())}

        m_img, info["C_image"] = fit_lr(zi.transform(img(tr)), y[tr], zi.transform(img(va)), y[va])
        m_sen, info["C_sensor"] = fit_lr(sen(tr), y[tr], sen(va), y[va])
        m_cal, info["C_calendar"] = fit_lr(cal(tr), y[tr], cal(va), y[va])
        m_early, info["C_early"] = fit_lr(both(tr), y[tr], both(va), y[va])
        gbm = max((HistGradientBoostingClassifier(max_iter=it, max_depth=3, learning_rate=0.1, random_state=0).fit(sen(tr), y[tr])
                   for it in (50, 200)), key=lambda m: mf1(y[va], m.predict_proba(sen(va))))
        info["gbm_iter"] = int(gbm.max_iter)
        mlps = [MLPClassifier((128,), alpha=1e-3, early_stopping=True, max_iter=200, random_state=s).fit(both(tr), y[tr])
                for s in MLP_SEEDS]

        pi_va, ps_va = m_img.predict_proba(zi.transform(img(va))), m_sen.predict_proba(sen(va))
        late = lambda pi, ps, w: np.log(pi + 1e-9) + w * np.log(ps + 1e-9)
        w = max(W_GRID, key=lambda w: (mf1(y[va], late(pi_va, ps_va, w)), -w))  # 동점이면 작은 w
        info["late_w"] = w
        info["val_macro_f1"] = {"image": mf1(y[va], pi_va), "sensor": mf1(y[va], ps_va),
                                "late": mf1(y[va], late(pi_va, ps_va, w)),
                                "early_lr": mf1(y[va], m_early.predict_proba(both(va)))}

        pi, ps = m_img.predict_proba(zi.transform(img(te))), m_sen.predict_proba(sen(te))
        pred["image"][te], pred["sensor"][te] = pi, ps
        pred["sensor_gbm"][te] = gbm.predict_proba(sen(te))
        pred["calendar"][te] = m_cal.predict_proba(cal(te))
        pred["early_lr"][te] = m_early.predict_proba(both(te))
        pred["early_mlp"][te] = np.mean([m.predict_proba(both(te)) for m in mlps], axis=0)
        lg = late(pi, ps, w)
        pred["late"][te] = np.exp(lg - lg.max(1, keepdims=True))
        chosen.append(info)
        print(name, "fold", k, info, flush=True)

    hard = {m: pred[m].argmax(1) for m in MODELS}
    res = {m: {"macro_f1": f1_score(y, hard[m], average="macro"), "accuracy": accuracy_score(y, hard[m]),
               "f1_by_grade": dict(zip(GRADES, f1_score(y, hard[m], average=None, labels=[0, 1, 2]).tolist()))} for m in MODELS}
    # 과원 단위 재표집
    farms = sorted(set(farm))
    idx = {f: np.where(farm == f)[0] for f in farms}
    rng = np.random.default_rng(0)
    boots = {m: [] for m in MODELS}
    for _ in range(BOOT):
        take = np.concatenate([idx[farms[i]] for i in rng.integers(0, len(farms), len(farms))])
        for m in MODELS:
            boots[m].append(f1_score(y[take], hard[m][take], average="macro"))
    boots = {m: np.array(v) for m, v in boots.items()}
    for m in MODELS:
        res[m]["macro_f1_ci95"] = np.percentile(boots[m], [2.5, 97.5]).tolist()
    # 최고 단일 입력: 검증 macro-F1 평균이 높은 쪽(시험 결과로 고르지 않는다)
    v_img = np.mean([c["val_macro_f1"]["image"] for c in chosen])
    v_sen = np.mean([c["val_macro_f1"]["sensor"] for c in chosen])
    single = "image" if v_img >= v_sen else "sensor"
    diffs = {}
    for a, b in [("late", single), ("early_lr", single), ("early_mlp", single), ("late", "early_lr"), ("late", "early_mlp"),
                 ("sensor", "calendar"), ("late", "image"), ("early_lr", "image"), ("early_mlp", "image")]:
        d = boots[a] - boots[b]
        diffs[f"{a}-{b}"] = {"diff": res[a]["macro_f1"] - res[b]["macro_f1"], "ci95": np.percentile(d, [2.5, 97.5]).tolist(),
                             "p_boot_le_0": float((d <= 0).mean())}
    return {"best_single_by_validation": single, "models": res, "paired_differences": diffs, "folds": chosen}, hard


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    meta = list(csv.DictReader(open(ROOT / "fusion" / "jangsu_meta.csv", encoding="utf-8")))
    emb = np.load(ROOT / "fusion" / "jangsu_emb.npy").astype(np.float32)
    assert len(meta) == len(emb)
    farm_fold = {r["farm"]: int(r["farm_fold"]) for r in
                 csv.DictReader(open(ROOT / "splits" / "aihub_jangsu_apple_farms.csv", encoding="utf-8"))}
    y = np.array([GRADES.index(r["grade"]) for r in meta])
    farm = np.array([r["pos"] for r in meta])
    sens = np.array([[float(r[s]) for s in SENSORS] for r in meta], dtype=np.float32)
    doy = np.array([int(np.datetime64(f"{r['date'][:4]}-{r['date'][4:6]}-{r['date'][6:]}").astype("datetime64[D]").astype(object).timetuple().tm_yday)
                    for r in meta], dtype=np.float32)
    folds = {"farm": np.array([farm_fold[f] for f in farm]),
             "random": np.array([int(hashlib.sha256(f"{SEED}|{r['objkey']}".encode()).hexdigest(), 16) % 5 for r in meta])}
    keys = {(r["pos"], r["date"]) for r in meta}
    report = {"design": "docs/융합비교_설계.md", "n_fruits": len(meta), "farms": len(set(farm)), "farm_dates": len(keys),
              "grade_counts": {g: int((y == i).sum()) for i, g in enumerate(GRADES)}, "protocols": {}}
    for name, fold in folds.items():
        # 시험 과실과 같은 과원·날짜의 과실이 학습에 있는 비율
        shared = []
        fd = np.array([f"{r['pos']}|{r['date']}" for r in meta])
        for k in range(5):
            te = fold == k
            tr = ~te & (fold != (k + 1) % 5)
            shared.append(np.isin(fd[te], np.unique(fd[tr])).mean())
        res, hard = run_protocol(name, fold, emb, sens, doy, y, farm)
        res["test_fruits_sharing_farm_date_with_train"] = float(np.mean(shared))
        report["protocols"][name] = res
        with open(OUT / f"predictions_{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["objkey", "farm", "fold", "grade"] + MODELS)
            for i, r in enumerate(meta):
                w.writerow([r["objkey"], r["pos"], int(fold[i]), r["grade"]] + [GRADES[hard[m][i]] for m in MODELS])
    report["leakage_gap_random_minus_farm"] = {m: report["protocols"]["random"]["models"][m]["macro_f1"]
                                               - report["protocols"]["farm"]["models"][m]["macro_f1"] for m in MODELS}
    (OUT / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, r in report["protocols"].items():
        print(f"== {name}  (시험 과실 중 학습에 같은 과원·날짜가 있는 비율 {r['test_fruits_sharing_farm_date_with_train']:.2f}, 최고 단일 입력 {r['best_single_by_validation']})")
        for m in MODELS:
            v = r["models"][m]
            print(f"  {m:11s} macro-F1 {v['macro_f1']:.3f} [{v['macro_f1_ci95'][0]:.3f}, {v['macro_f1_ci95'][1]:.3f}] acc {v['accuracy']:.3f}")
        for k, d in r["paired_differences"].items():
            print(f"  {k:22s} {d['diff']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
