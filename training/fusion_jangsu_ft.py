from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

ROOT = Path.home() / "apple_p3"
RUN = ROOT / "runs" / "jangsu_ft"
SENSORS = ["soil_ec", "soil_t", "soil_h", "soil_p", "temp", "hum", "sun"]
GRADES = ["A", "B", "C"]
C_GRID = [0.01, 0.1, 1.0]
W_GRID = [0.0, 0.25, 0.5, 1.0, 2.0]
MODELS = ["image_ft", "sensor", "joint_ft", "late_ft"]
BOOT = 2000


def mf1(y, hard):
    return f1_score(y, hard, average="macro", labels=[0, 1, 2])


def load(protocol, mode):
    out = {}
    for r in csv.DictReader(open(RUN / f"{protocol}_{mode}_preds.csv", encoding="utf-8")):
        out[(int(r["test_fold"]), r["split"], r["objkey"])] = np.array([float(r["p_A"]), float(r["p_B"]), float(r["p_C"])])
    return out


def main() -> int:
    meta = {r["objkey"]: r for r in csv.DictReader(open(ROOT / "fusion" / "jangsu_meta.csv", encoding="utf-8"))}
    report = {"design": "docs/융합비교_설계.md 7절", "protocols": {}}
    for protocol in ("farm", "random"):
        img, joint = load(protocol, "image"), load(protocol, "joint")
        rows = {m: [] for m in MODELS}
        truth, farms, folds = [], [], []
        for k in range(5):
            val = sorted(o for (f, s, o) in img if f == k and s == "val")
            test = sorted(o for (f, s, o) in img if f == k and s == "test")
            train = sorted(set(meta) - set(val) - set(test))
            X = lambda keys: np.array([[float(meta[o][s]) for s in SENSORS] for o in keys])
            Y = lambda keys: np.array([GRADES.index(meta[o]["grade"]) for o in keys])
            sc = StandardScaler().fit(X(train))
            m_sen = max((LogisticRegression(C=c, max_iter=500).fit(sc.transform(X(train)), Y(train)) for c in C_GRID),
                        key=lambda m: mf1(Y(val), m.predict(sc.transform(X(val)))))
            pi_v = np.array([img[(k, "val", o)] for o in val])
            ps_v = m_sen.predict_proba(sc.transform(X(val)))
            late = lambda pi, ps, w: np.log(pi + 1e-9) + w * np.log(ps + 1e-9)
            w = max(W_GRID, key=lambda w: (mf1(Y(val), late(pi_v, ps_v, w).argmax(1)), -w))
            pi = np.array([img[(k, "test", o)] for o in test])
            ps = m_sen.predict_proba(sc.transform(X(test)))
            rows["image_ft"].append(pi.argmax(1))
            rows["sensor"].append(ps.argmax(1))
            rows["joint_ft"].append(np.array([joint[(k, "test", o)] for o in test]).argmax(1))
            rows["late_ft"].append(late(pi, ps, w).argmax(1))
            truth.append(Y(test))
            farms += [meta[o]["pos"] for o in test]
            folds.append({"fold": k, "late_w": w, "n_test": len(test)})
        y, farm = np.concatenate(truth), np.array(farms)
        hard = {m: np.concatenate(v) for m, v in rows.items()}
        names = sorted(set(farm))
        idx = {f: np.where(farm == f)[0] for f in names}
        rng = np.random.default_rng(0)
        boots = {m: [] for m in MODELS}
        for _ in range(BOOT):
            take = np.concatenate([idx[names[i]] for i in rng.integers(0, len(names), len(names))])
            for m in MODELS:
                boots[m].append(mf1(y[take], hard[m][take]))
        boots = {m: np.array(v) for m, v in boots.items()}
        res = {m: {"macro_f1": mf1(y, hard[m]), "macro_f1_ci95": np.percentile(boots[m], [2.5, 97.5]).tolist(),
                   "accuracy": accuracy_score(y, hard[m]),
                   "f1_by_grade": dict(zip(GRADES, f1_score(y, hard[m], average=None, labels=[0, 1, 2]).tolist()))} for m in MODELS}
        diffs = {}
        for a, b in (("joint_ft", "image_ft"), ("late_ft", "image_ft"), ("late_ft", "joint_ft")):
            d = boots[a] - boots[b]
            diffs[f"{a}-{b}"] = {"diff": res[a]["macro_f1"] - res[b]["macro_f1"], "ci95": np.percentile(d, [2.5, 97.5]).tolist()}
        report["protocols"][protocol] = {"n": int(len(y)), "models": res, "paired_differences": diffs, "folds": folds}
    report["leakage_gap_random_minus_farm"] = {m: report["protocols"]["random"]["models"][m]["macro_f1"]
                                               - report["protocols"]["farm"]["models"][m]["macro_f1"] for m in MODELS}
    (RUN / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for p, r in report["protocols"].items():
        print("==", p, [f["late_w"] for f in r["folds"]])
        for m in MODELS:
            v = r["models"][m]
            print(f"  {m:9s} macro-F1 {v['macro_f1']:.3f} [{v['macro_f1_ci95'][0]:.3f}, {v['macro_f1_ci95'][1]:.3f}] acc {v['accuracy']:.3f}")
        for k, d in r["paired_differences"].items():
            print(f"  {k:20s} {d['diff']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]")
    print("누수 격차", {k: round(v, 3) for k, v in report["leakage_gap_random_minus_farm"].items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
