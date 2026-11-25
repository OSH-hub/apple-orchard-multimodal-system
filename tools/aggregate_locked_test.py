"""잠금 시험 평가 결과 집계(평가프로토콜 4-4절, 4-5절). 로컬에서 실행: python tools/aggregate_locked_test.py
입력: results/locked_test_20261125/ 의 원본 JSON, results/replicates_20261125/ (탐지 검증 값), results/al_20261124/ (탐지 AL 검증 값)
출력: results/locked_test_20261125/locked_test_summary.json 과 표준 출력
"""
import json
import math
import statistics as st

R = "results/locked_test_20261125/"
V = "results/replicates_20261125/"
T975_DF9 = 2.262


def L(f):
    return json.load(open(f, encoding="utf-8"))


def ms(v):
    return {"by_seed": [round(x, 4) for x in v], "mean": round(st.mean(v), 4), "sd": round(st.stdev(v), 4)}


def paired(v):
    m = st.mean(v)
    h = T975_DF9 * st.stdev(v) / math.sqrt(len(v))
    return {"mean": round(m, 4), "ci95": [round(m - h, 4), round(m + h, 4)], "min": round(min(v), 4), "max": round(max(v), 4),
            "positive_seeds": sum(x > 0 for x in v)}


out = {"note": "locked test split, evaluated once on 2026-11-25; configurations frozen in docs/평가프로토콜.md 4-4 and 4-5"}

print("=== DETECTION")
det = {}
for ds in ["optima", "erwiam_within", "erwiam_primary"]:
    T = [L(f"{R}detection_{ds}_s{s}.json") for s in (0, 1, 2)]
    Vv = [L(f"{V}ensemble_{ds}_s{s}.json") for s in (0, 1, 2)]
    b = T[0]["bootstrap"]
    d = {"test_groups": b["groups"], "test_images": b["images"]}
    print("==", ds, b["groups"], "groups", b["images"], "images")

    def line(name, get):
        t, v = [get(j) for j in T], [get(j) for j in Vv]
        e = {"test_map50": ms([x["map50"] for x in t]), "val_map50": ms([x["map50"] for x in v]),
             "test_precision": [x["precision"] for x in t], "test_recall": [x["recall"] for x in t], "test_f1": [x["f1"] for x in t],
             "val_f1": [x["f1"] for x in v], "conf_fixed_from_val": [x["operating_conf_fixed_from_val"] for x in t],
             "test_map50_ci95_group": [x["map50_ci95"]["group"] for x in t], "test_map50_ci95_image": [x["map50_ci95"]["image"] for x in t],
             "test_by_class": [x["by_class"] for x in t]}
        d[name] = e
        print(f" {name:20s} test", e["test_map50"]["by_seed"], "mean", e["test_map50"]["mean"], "sd", e["test_map50"]["sd"],
              "| val mean", e["val_map50"]["mean"], "| F1", e["test_f1"], "P", e["test_precision"], "R", e["test_recall"])
        print("      CIgrp", e["test_map50_ci95_group"], "CIimg", e["test_map50_ci95_image"])
        print("      cls", e["test_by_class"])

    en, sg = list(T[0]["ensemble"])[0], list(T[0]["single"])[0]
    line("ensemble_" + en, lambda j: j["ensemble"][en])
    line("single_" + sg, lambda j: j["single"][sg])
    df = [j["ensemble"][en]["minus_single_paired"][sg] for j in T]
    d["ensemble_minus_single"] = {"difference": ms([x["difference"] for x in df]), "ci95_group": [x["ci95"]["group"] for x in df],
                                  "ci95_image": [x["ci95"]["image"] for x in df]}
    print("  diff", d["ensemble_minus_single"])
    if "two_class_model" in T[0]:
        line("two_class", lambda j: j["two_class_model"])
    det[ds] = d
out["detection"] = det

print("=== AL DETECTION")
A = [L(f"{R}al_detection_s{s}.json") for s in (0, 1, 2)]
O = [L(f"results/al_20261124/al_detection_s{s}.json") for s in (0, 1, 2)]


def entry(j, tag):
    if tag == "r0":
        return j["arms"]["random"][0]
    if tag == "random_r2_repeat":
        return j["noise_floor_repeat_of_random_r2"]
    a, r = tag.split("_r")
    return j["arms"][a][int(r)]


ad = {"test_images": A[0]["test_images"], "test_groups": A[0]["test_groups"], "models": {}, "differences_test_map50": {}}
for tag in A[0]["models"]:
    m = [j["models"][tag] for j in A]
    ad["models"][tag] = {"test_map50": ms([x["map50"] for x in m]), "val_map50": ms([entry(j, tag)["map50"] for j in O]),
                         "test_f1_at_val_conf": [x["test_at_that_conf"]["f1"] for x in m],
                         "test_precision_at_val_conf": [x["test_at_that_conf"]["precision"] for x in m],
                         "test_recall_at_val_conf": [x["test_at_that_conf"]["recall"] for x in m],
                         "test_map50_by_class": [x["map50_by_class"] for x in m]}
    print(f" {tag:18s} test", ad["models"][tag]["test_map50"], "| val", ad["models"][tag]["val_map50"]["mean"], "| F1",
          ad["models"][tag]["test_f1_at_val_conf"])
for a, b in [("uncertainty_r1", "random_r1"), ("uncertainty_r2", "random_r2"), ("random_r2", "random_r2_repeat"),
             ("uncertainty_r2", "r0"), ("random_r2", "r0")]:
    v = [j["models"][a]["map50"] - j["models"][b]["map50"] for j in A]
    vv = [entry(j, a)["map50"] - entry(j, b)["map50"] for j in O]
    k = f"{a}_minus_{b}"
    ad["differences_test_map50"][k] = {**ms(v), "val_mean": round(st.mean(vv), 4),
                                       "own_formula_by_seed": [j["paired_difference_own_formula"][k]["difference"] for j in A],
                                       "own_formula_ci95_group_by_seed": [j["paired_difference_own_formula"][k]["ci95_group"] for j in A]}
    print(f" {k:36s} test", ad["differences_test_map50"][k]["by_seed"], "mean", round(st.mean(v), 4), "| val mean", round(st.mean(vv), 4),
          "| CI", ad["differences_test_map50"][k]["own_formula_ci95_group_by_seed"])
out["al_detection"] = ad

print("=== AL CLASSIFICATION")
ac = {}
for setting in ("main", "low"):
    J = [L(f"{R}al_classification/{setting}_s{s}.json") for s in range(10)]
    Oj = [L(f"{R}al_classification_val_original/{setting}_s{s}.json") for s in range(10)]

    def get(j, tag, split):
        e = entry(j, tag)
        return (e["test"] if split == "test" else e)["macro_f1"]

    e = {"seeds": 10, "test_images": J[0]["test_images"], "interval_note": "paired t over seeds (df 9)"}
    for t in ["r0", "uncertainty_r1", "uncertainty_r2", "random_r1", "random_r2", "random_r2_repeat"]:
        tv, rv, ov = [get(j, t, "test") for j in J], [get(j, t, "val") for j in J], [get(j, t, "val") for j in Oj]
        e[t] = {"test_macro_f1": {"mean": round(st.mean(tv), 4), "min": round(min(tv), 4), "max": round(max(tv), 4)},
                "val_rerun_mean": round(st.mean(rv), 4), "val_original_mean": round(st.mean(ov), 4),
                "max_abs_val_rerun_minus_original": round(max(abs(a - b) for a, b in zip(rv, ov)), 4)}
        print(f" {setting} {t:18s} test {e[t]['test_macro_f1']} | val rerun {e[t]['val_rerun_mean']} orig {e[t]['val_original_mean']}"
              f" maxdiff {e[t]['max_abs_val_rerun_minus_original']}")
    for a, b in [("uncertainty_r2", "r0"), ("random_r2", "r0"), ("uncertainty_r2", "random_r2"), ("uncertainty_r1", "random_r1")]:
        e[f"{a}_minus_{b}"] = {"test": paired([get(j, a, "test") - get(j, b, "test") for j in J]),
                               "val_rerun": paired([get(j, a, "val") - get(j, b, "val") for j in J])}
        print(f"   {a}-{b} test", e[f"{a}_minus_{b}"]["test"], "| val rerun", e[f"{a}_minus_{b}"]["val_rerun"])
    nf = [abs(get(j, "random_r2", "test") - get(j, "random_r2_repeat", "test")) for j in J]
    e["noise_floor_abs_random_r2_minus_repeat_test"] = {"mean": round(st.mean(nf), 4), "min": round(min(nf), 4), "max": round(max(nf), 4)}
    print("   noise", e["noise_floor_abs_random_r2_minus_repeat_test"])
    ac[setting] = e
out["al_classification"] = ac

print("=== FLOWER")
fb, fv, fl = L(R + "flower_baseline_test.json"), L(R + "flower_variants_test.json"), {}
for task in fb["tasks"]:
    fl[task] = {"samples": fb["tasks"][task]["samples"], "days": fb["tasks"][task]["days"]}
    for s in ("val", "test"):
        for k, v in fb["tasks"][task]["models"][s].items():
            fl[task][f"{k}_{s}"] = {"mae": round(v["mae"], 3), "ci95_day": [round(x, 3) for x in v["mae_ci95_day_bootstrap"]],
                                    "rmse": round(v["rmse"], 3), "bias": round(v["bias"], 3)}
        for k, v in fv["tasks"][task].items():
            fl[task][f"lstm_{k}_{s}"] = {"mae": round(v[s]["mae"], 3), "ci95_day": [round(x, 3) for x in v[s]["mae_ci95_day_bootstrap"]],
                                         "rmse": round(v[s]["rmse"], 3), "bias": round(v[s]["bias"], 3),
                                         "per_seed_mae": [round(x, 3) for x in v[s]["per_seed_mae"]]}
    print(task, fl[task]["samples"], fl[task]["days"])
    for k, v in fl[task].items():
        if isinstance(v, dict) and "mae" in v:
            print(f"   {k:24s} MAE {v['mae']} {v['ci95_day']} RMSE {v['rmse']} bias {v['bias']}")
out["flower_temperature"] = fl
json.dump(out, open(R + "locked_test_summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
