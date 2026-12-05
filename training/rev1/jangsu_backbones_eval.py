import csv, json, sys
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import fusion_jangsu as FJ
ROOT = Path.home() / "apple_p3"
OUT = ROOT / "runs" / "rev1_jangsu_backbones"; OUT.mkdir(parents=True, exist_ok=True)
meta = list(csv.DictReader(open(ROOT / "fusion" / "jangsu_meta.csv", encoding="utf-8")))
farm_fold = {r["farm"]: int(r["farm_fold"]) for r in csv.DictReader(open(ROOT / "splits" / "aihub_jangsu_apple_farms.csv", encoding="utf-8"))}
y = np.array([FJ.GRADES.index(r["grade"]) for r in meta]); farm = np.array([r["pos"] for r in meta])
fold = np.array([farm_fold[f] for f in farm])
embs = {"resnet50_original": ROOT / "fusion" / "jangsu_emb.npy", **{p.stem.replace("jangsu_emb_", ""): p for p in sorted((ROOT / "fusion" / "rev1").glob("jangsu_emb_*.npy"))}}
farms = sorted(set(farm)); idx = {f: np.where(farm == f)[0] for f in farms}
rng = np.random.default_rng(0); draws = [np.concatenate([idx[farms[i]] for i in rng.integers(0, len(farms), len(farms))]) for _ in range(FJ.BOOT)]
rep = {"n": len(y), "farms": len(farms), "chance_macro_f1_majority": None, "backbones": {}}
groups = {}
for r in meta: groups.setdefault((r["pos"], r["date"]), set()).add(tuple(r[s] for s in FJ.SENSORS))
rep["sensor_vectors_per_farm_date"] = {"groups": len(groups), "groups_with_one_vector": sum(len(v) == 1 for v in groups.values()),
                                       "max_vectors": max(len(v) for v in groups.values())}
prior = np.bincount(y, minlength=3) / len(y)
rep["grade_share"] = dict(zip(FJ.GRADES, prior.round(4).tolist()))
rep["chance_macro_f1_majority"] = float(f1_score(y, np.full(len(y), prior.argmax()), average="macro"))
for name, path in embs.items():
    emb = np.load(path).astype(np.float32); pred = np.zeros(len(y), int); Cs = []
    for k in range(5):
        te, va = fold == k, fold == (k + 1) % 5; tr = ~te & ~va
        sc = StandardScaler().fit(emb[tr]); pca = PCA(min(256, emb.shape[1]), random_state=0).fit(sc.transform(emb[tr]))
        img = lambda i: pca.transform(sc.transform(emb[i])); zi = StandardScaler().fit(img(tr))
        m, c = FJ.fit_lr(zi.transform(img(tr)), y[tr], zi.transform(img(va)), y[va]); Cs.append(c)
        pred[te] = m.predict_proba(zi.transform(img(te))).argmax(1)
    b = np.array([f1_score(y[d], pred[d], average="macro") for d in draws])
    rep["backbones"][name] = {"dim": int(emb.shape[1]), "macro_f1": float(f1_score(y, pred, average="macro")),
                              "macro_f1_ci95": np.percentile(b, [2.5, 97.5]).tolist(), "C_by_fold": Cs,
                              "confusion_rows_true_cols_pred": confusion_matrix(y, pred, labels=[0, 1, 2]).tolist()}
    print(name, rep["backbones"][name]["macro_f1"], flush=True)
(OUT / "summary.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
print(json.dumps(rep, indent=1)[:3000])
