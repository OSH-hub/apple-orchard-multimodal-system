"""서비스용 당도 등급 모델(영상·센서 후기 융합)을 내보낸다. 서버 ts 환경(sklearn)에서 실행한다.

융합비교 설계(docs/융합비교_설계.md) 4절의 과원 제외 분할 겹 0을 그대로 다시 맞춘다:
학습 = 겹 2·3·4 과원, 검증 = 겹 1 과원(C와 w 선택), 겹 0 과원은 쓰지 않는다.
다시 맞춘 모델의 검증 macro-F1이 runs/fusion_jangsu/summary.json 의 기록값과 같아야 내보낸다.
서비스는 sklearn 없이 계산하므로 계수를 numpy 배열로 저장한다.

실행: python service/export_grade.py
출력: ~/apple_p3/service_models/grade_v1/model.npz, meta.json (backbone.pt 와 selftest 는 export_extra.py 가 채운다)
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "training"))
import fusion_jangsu as F

ROOT = Path.home() / "apple_p3"
OUT = ROOT / "service_models" / "grade_v1"
FOLD = 0


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    meta = list(csv.DictReader(open(ROOT / "fusion" / "jangsu_meta.csv", encoding="utf-8")))
    emb = np.load(ROOT / "fusion" / "jangsu_emb.npy").astype(np.float32)
    farm_fold = {r["farm"]: int(r["farm_fold"]) for r in
                 csv.DictReader(open(ROOT / "splits" / "aihub_jangsu_apple_farms.csv", encoding="utf-8"))}
    y = np.array([F.GRADES.index(r["grade"]) for r in meta])
    fold = np.array([farm_fold[r["pos"]] for r in meta])
    sens = np.array([[float(r[s]) for s in F.SENSORS] for r in meta], dtype=np.float32)
    te, va = fold == FOLD, fold == (FOLD + 1) % 5
    tr = ~te & ~va
    sc = StandardScaler().fit(emb[tr])
    pca = PCA(256, random_state=0).fit(sc.transform(emb[tr]))
    img = lambda idx: pca.transform(sc.transform(emb[idx]))
    zi = StandardScaler().fit(img(tr))
    zs = StandardScaler().fit(sens[tr])
    m_img, c_img = F.fit_lr(zi.transform(img(tr)), y[tr], zi.transform(img(va)), y[va])
    m_sen, c_sen = F.fit_lr(zs.transform(sens[tr]), y[tr], zs.transform(sens[va]), y[va])
    pi, ps = m_img.predict_proba(zi.transform(img(va))), m_sen.predict_proba(zs.transform(sens[va]))
    late = lambda a, b, w: np.log(a + 1e-9) + w * np.log(b + 1e-9)
    w = max(F.W_GRID, key=lambda w: (F.mf1(y[va], late(pi, ps, w)), -w))
    val = {"image": F.mf1(y[va], pi), "sensor": F.mf1(y[va], ps), "late": F.mf1(y[va], late(pi, ps, w))}

    summary = json.loads((ROOT / "runs" / "fusion_jangsu" / "summary.json").read_text(encoding="utf-8"))["protocols"]["farm"]
    rec = summary["folds"][FOLD]
    diff = {k: abs(val[k] - rec["val_macro_f1"][k]) for k in val}
    print("val macro-F1", val, "recorded", rec["val_macro_f1"], "C", c_img, c_sen, "w", w)
    assert max(diff.values()) < 1e-9 and (c_img, c_sen, w) == (rec["C_image"], rec["C_sensor"], rec["late_w"]), diff

    # sklearn 없이 같은 확률이 나오는지 확인한다
    arr = {"sc_mean": sc.mean_, "sc_scale": sc.scale_, "pca_mean": pca.mean_, "pca_components": pca.components_,
           "zi_mean": zi.mean_, "zi_scale": zi.scale_, "zs_mean": zs.mean_, "zs_scale": zs.scale_,
           "img_coef": m_img.coef_, "img_intercept": m_img.intercept_, "sen_coef": m_sen.coef_, "sen_intercept": m_sen.intercept_}
    arr = {k: np.asarray(v, dtype=np.float64) for k, v in arr.items()}

    def plain(e, s):
        x = ((e - arr["sc_mean"]) / arr["sc_scale"] - arr["pca_mean"]) @ arr["pca_components"].T
        x = (x - arr["zi_mean"]) / arr["zi_scale"]
        a = softmax(x @ arr["img_coef"].T + arr["img_intercept"])
        b = softmax(((s - arr["zs_mean"]) / arr["zs_scale"]) @ arr["sen_coef"].T + arr["sen_intercept"])
        return a, b

    a, b = plain(emb[va].astype(np.float64), sens[va].astype(np.float64))
    print("numpy vs sklearn max abs diff", float(np.abs(a - pi).max()), float(np.abs(b - ps).max()))
    assert np.abs(a - pi).max() < 1e-4 and np.abs(b - ps).max() < 1e-4
    np.savez(OUT / "model.npz", **arr)

    # 시작 점검용 표본: 검증 과원 과실 6개(등급별 2개). 기대 확률은 저장된 특징으로 계산한 값이다.
    files = {}
    for part in ("train", "val"):
        for r in csv.DictReader(open(Path.home() / "apple_smartfarm" / "data" / "crops" / f"{part}_meta.csv", encoding="utf-8")):
            files[r["objkey"]] = r["file"]
    cases = []
    for g in range(3):
        for i in np.where(va & (y == g))[0][:2]:
            pa, pb = plain(emb[i:i + 1].astype(np.float64), sens[i:i + 1].astype(np.float64))
            lg = late(pa, pb, w)
            cases.append({"row": int(i), "objkey": meta[i]["objkey"], "file": files[meta[i]["objkey"]],
                          "sensors": {s: float(meta[i][s]) for s in F.SENSORS},
                          "expected_fusion": softmax(lg)[0].tolist(), "expected_image_only": pa[0].tolist()})
    m = summary["models"]
    out = {"task": "grade", "version": "grade_v1", "note": "당도 등급 A/B/C, 영상·센서 후기 융합(겹 0 구성)", "grades": F.GRADES,
           "sensors": F.SENSORS, "late_w": w, "C_image": c_img, "C_sensor": c_sen,
           "val": {"macro_f1_late": val["late"], "macro_f1_image": val["image"], "macro_f1_sensor": val["sensor"]},
           "farm_excluded_cross_fold": {"macro_f1_late": m["late"]["macro_f1"], "macro_f1_image": m["image"]["macro_f1"],
                                        "source": "results/fusion_20261123/fusion_jangsu_summary.json"},
           "trained_on": f"장수 과실 크롭, 겹 {FOLD} 구성의 학습 과원 {int(tr.sum())}개 과실",
           "validated_on": f"겹 {(FOLD + 1) % 5} 과원 {int(va.sum())}개 과실", "label_note": "NIR 판독 구간의 당도 등급. 생육단계·병해가 아님",
           "val_farms": sorted({r["pos"] for r, v in zip(meta, va) if v}), "selftest": cases}
    (OUT / "meta.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
