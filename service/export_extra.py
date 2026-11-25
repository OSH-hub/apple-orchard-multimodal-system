"""2차 통합용 모델을 내보낸다(docs/API_화면_설계.md 7절). 서버 detection 환경에서 실행한다.

새로 고르는 것은 없다. 임계값과 검증 성능은 이미 기록된 검증 결과 파일에서 옮겨 적고, 시험 분할은 읽지 않는다.
 - 탐지: 2클래스 모델, 묶음(구성 모델 가중치 사본), 액티브러닝 회차별 모델(r1·r2는 대기 폴더)
 - 잎 분류: 액티브러닝 주 설정 시드 0을 같은 난수로 다시 학습해 r0과 불확실성 2회차 가중치를 저장한다.
   검증 macro-F1이 runs/al_classification/main_s0.json 의 기록값과 같아야 저장한다.
 - 당도 등급: export_grade.py 가 만든 grade_v1 에 영상 특징 추출기 가중치와 전처리 설정을 더한다.

실행: python service/export_extra.py <gpu 번호>   (export_grade.py 를 먼저 실행한다)
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path.home() / "apple_p3"
OUT = ROOT / "service_models"
STAGE = ROOT / "service_models_staging"
SEED = 0
sys.path.insert(0, str(ROOT / "training"))

sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
load = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))


def write(d, meta):
    (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(meta["version"], {k: meta[k] for k in ("alert_conf", "val") if k in meta}, flush=True)


def detectors():
    names4 = {0: "FLOWER", 1: "SHOOT_", 2: "MAYBE_", 3: "LEAF__"}
    rule = "검증 분할에서 전체 상자 기준 F1이 최대가 되는 신뢰도(평가프로토콜 4-4절)"
    ev = {ds: load(ROOT / "runs" / "diagnosis" / f"ensemble_{ds}_s{SEED}.json") for ds in ("optima", "erwiam_within")}

    # 2클래스 모델
    d = OUT / "detect_fireblight_v2"
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "runs" / f"erwiam_within_merged_baseline_s{SEED}" / "weights" / "best.pt", d / "weights.pt")
    t = ev["erwiam_within"]["two_class_model"]
    write(d, {"task": "fireblight", "version": "detect_fireblight_v2", "default": True, "note": "yolov8m 2클래스(FLOWER / SYMPTOM), 보조 분할",
              "source_run": f"erwiam_within_merged_baseline_s{SEED}", "imgsz": 1280, "names": {0: "FLOWER", 1: "SYMPTOM"},
              "alert_conf": t["operating_conf_max_f1"], "alert_conf_rule": rule,
              "val": {"map50": t["map50"], "precision": t["precision"], "recall": t["recall"]},
              "trained_on": "erwiam_within 학습 분할(2클래스 라벨)", "validated_on": "erwiam_within 검증 분할",
              "weights_sha256": sha(d / "weights.pt")})

    # 묶음
    import eval_ensemble as E
    for ds, task, version, key, names, default in (("optima", "scab", "detect_scab_ens5", "all_five", {0: "apple_scab"}, True),
                                                   ("erwiam_within", "fireblight", "detect_fireblight_ens3", "all_three", names4, False)):
        d = OUT / version
        d.mkdir(parents=True, exist_ok=True)
        e = ev[ds]["ensemble"][key]
        members = []
        for tag in e["models"]:
            shutil.copy2(ROOT / "runs" / f"{ds}_{tag}_s{SEED}" / "weights" / "best.pt", d / f"{tag}.pt")
            members.append({"file": f"{tag}.pt", "imgsz": E.MODELS[ds][tag], "source_run": f"{ds}_{tag}_s{SEED}", "sha256": sha(d / f"{tag}.pt")})
        write(d, {"task": task, "version": version, "default": default, "kind": "ensemble",
                  "note": f"{len(members)}개 모델 묶음(클래스별 상자 가중 평균)", "members": members, "member_conf": 0.001,
                  "fusion_iou": E.IOU, "imgsz": max(m["imgsz"] for m in members), "names": names,
                  "alert_conf": e["operating_conf_max_f1"], "alert_conf_rule": rule,
                  "val": {"map50": e["map50"], "precision": e["precision"], "recall": e["recall"]},
                  "trained_on": f"{ds} 학습 분할", "validated_on": f"{ds} 검증 분할"})

    # 액티브러닝 회차별 모델(불확실성 선정). r0만 바로 등록하고 r1·r2는 대기 폴더에 둔다(S9에서 옮긴다).
    al = load(ROOT / "runs" / "al_detection" / f"s{SEED}.json")
    fixed = load(ROOT / "runs" / "locked_test" / f"al_detection_s{SEED}.json")["models"]  # 검증에서 정한 신뢰도와 그때의 검증 P/R만 쓴다
    for h in al["arms"]["uncertainty"]:
        r = h["round"]
        tag = "r0" if r == 0 else f"uncertainty_r{r}"
        d = (OUT if r == 0 else STAGE) / f"detect_fireblight_al_r{r}"
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / "runs" / "al_detection" / "train" / f"s{SEED}_{tag}" / "weights" / "last.pt", d / "weights.pt")
        f = fixed[tag]
        write(d, {"task": "fireblight", "version": f"detect_fireblight_al_r{r}", "note": f"적응 계열 {r}회차(라벨 {h['labelled_images']}장)",
                  "source_run": f"al_detection/train/s{SEED}_{tag}", "imgsz": 1280, "names": names4,
                  "alert_conf": f["conf_fixed_from_val"], "alert_conf_rule": rule,
                  "val": {"map50": h["map50"], "precision": f["val_at_that_conf"]["precision"], "recall": f["val_at_that_conf"]["recall"]},
                  "adaptation": {"lineage": f"erwiam_within_al_s{SEED}", "round": r, "labelled_images": h["labelled_images"],
                                 "pool_images": al["pool_images"], "selection": "uncertainty" if r else "initial",
                                 "acquired": h.get("acquired", [])},
                  "trained_on": f"erwiam_within 학습 분할 가운데 {h['labelled_images']}장", "validated_on": "erwiam_within 검증 분할",
                  "weights_sha256": sha(d / "weights.pt")})


def leaf(gpu):
    import al_classification as A
    device = torch.device(f"cuda:{gpu}")
    setting = "main"
    rec = load(ROOT / "runs" / "al_classification" / f"{setting}_s{SEED}.json")
    init_frac, round_frac = A.SETTINGS[setting]
    rows = [r for r in csv.DictReader(open(ROOT / "splits" / "plantvillage_apple_rgb.csv", encoding="utf-8")) if r["split"] in ("train", "val")]
    for r in rows:
        r["y"] = A.CLASSES.index(r["class"])
    pool, val = [r for r in rows if r["split"] == "train"], [r for r in rows if r["split"] == "val"]
    groups = {}
    for r in pool:
        groups.setdefault(r["group_id"], []).append(r)
    sizes = {g: len(v) for g, v in groups.items()}
    hashed = sorted(groups, key=lambda g: hashlib.sha256(f"{A.SPLIT_SEED}|{SEED}|{g}".encode()).hexdigest())
    rank = {g: i for i, g in enumerate(hashed)}
    l0 = []
    for c in A.CLASSES:
        mine = [g for g in hashed if groups[g][0]["class"] == c]
        l0 += A.take(mine, sizes, round(init_frac * sum(sizes[g] for g in mine)))
    l0.sort(key=lambda g: rank[g])
    budget = round(round_frac * len(pool))
    flat = lambda gs: [r for g in gs for r in groups[g]]

    def save(net, r, labelled, score, want):
        assert abs(score["macro_f1"] - want["macro_f1"]) < 1e-9, (r, score["macro_f1"], want["macro_f1"])  # 기록값과 같은 모델인지
        d = OUT / f"leaf_al_r{r}"
        d.mkdir(parents=True, exist_ok=True)
        torch.save(net.state_dict(), d / "weights.pt")
        pr = A.probs(net, val[:6] + val[-6:], device)
        cases = [{"file": f"data/plantvillage_apple/{x['relative_path']}", "class": x["class"], "expected": p.tolist()}
                 for x, p in zip(val[:6] + val[-6:], pr)]
        write(d, {"task": "leaf", "version": f"leaf_al_r{r}", "default": r == 2, "note": f"잎 3클래스 분류, 적응 계열 {r}회차(라벨 {len(flat(labelled))}장)",
                  "arch": "resnet50", "size": A.CFG["size"], "mean": A.MEAN, "std": A.STD, "classes": A.CLASSES,
                  "healthy_class": "Apple___healthy", "alert_rule": "확률이 가장 큰 클래스가 병해일 때",
                  "val": {"macro_f1": score["macro_f1"], "accuracy": score["accuracy"]},
                  "adaptation": {"lineage": f"plantvillage_al_main_s{SEED}", "round": r, "labelled_images": len(flat(labelled)),
                                 "pool_images": len(pool), "selection": "uncertainty" if r else "initial"},
                  "trained_on": f"PlantVillage 사과 잎 학습 분할 가운데 {len(flat(labelled))}장(배경이 단순한 잎 영상)",
                  "validated_on": f"PlantVillage 사과 잎 검증 분할 {len(val)}장", "weights_sha256": sha(d / "weights.pt"), "selftest": cases})

    net = A.train_model(flat(l0), SEED, device)
    save(net, 0, l0, A.score(net, val, device), rec["arms"]["uncertainty"][0])
    labelled = list(l0)
    for rnd in (1, 2):
        done = set(labelled)
        rest = [g for g in hashed if g not in done]
        rest_rows = flat(rest)
        p = A.probs(net, rest_rows, device)
        ent = -(p * np.log(p + 1e-12)).sum(1)
        gscore = {}
        for r, e in zip(rest_rows, ent):
            gscore.setdefault(r["group_id"], []).append(e)
        new = A.take(sorted(rest, key=lambda g: (-np.mean(gscore[g]), rank[g])), sizes, budget)
        assert new == rec["arms"]["uncertainty"][rnd]["acquired_groups"], f"round {rnd}: 선정이 기록과 다르다"
        labelled += new
        net = A.train_model(flat(labelled), SEED, device)
        s = A.score(net, val, device)
        print("leaf round", rnd, s["macro_f1"], rec["arms"]["uncertainty"][rnd]["macro_f1"], flush=True)
        if rnd == 2:
            save(net, 2, labelled, s, rec["arms"]["uncertainty"][2])


def grade(gpu):
    """영상 특징 추출기(ImageNet 사전학습 ResNet-50, extract_jangsu_embeddings.py 와 같은 모델)를 grade_v1 에 넣는다."""
    import timm
    from PIL import Image
    d = OUT / "grade_v1"
    meta = load(d / "meta.json")
    device = torch.device(f"cuda:{gpu}")
    model = timm.create_model("resnet50", pretrained=True, num_classes=0).eval()
    cfg = timm.data.resolve_data_config({}, model=model)
    torch.save(model.state_dict(), d / "backbone.pt")
    meta["backbone"] = {"arch": "resnet50", "file": "backbone.pt", "sha256": sha(d / "backbone.pt"),
                        "data_config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()}}
    # 서비스 방식(영상 한 장씩)으로 뽑은 특징과 저장된 특징(256장 묶음, float16)의 차이를 적어 둔다
    tf = timm.data.create_transform(**cfg)
    emb = np.load(ROOT / "fusion" / "jangsu_emb.npy")
    model.to(device)
    diffs = []
    with torch.no_grad(), torch.autocast("cuda"):
        for c in meta["selftest"]:
            e = model(tf(Image.open(c["file"]).convert("RGB"))[None].to(device)).float().cpu().numpy()[0]
            diffs.append(float(np.abs(e - emb[c["row"]].astype(np.float32)).max()))
    meta["backbone"]["max_abs_feature_diff_vs_stored_on_selftest"] = max(diffs)
    link = ROOT / "data" / "jangsu_crops"  # 서비스가 읽을 수 있는 자료 폴더 안에 링크를 둔다(P1 자료는 고치지 않는다)
    if not link.exists():
        link.symlink_to(Path.home() / "apple_smartfarm" / "data" / "crops")
    for c in meta["selftest"]:
        c["image_ref"] = "data/jangsu_crops/" + c["file"].split("/crops/", 1)[1]
    write(d, meta)
    print("grade feature diff", max(diffs), flush=True)


if __name__ == "__main__":
    gpu = int(sys.argv[1])
    STAGE.mkdir(parents=True, exist_ok=True)
    detectors()
    grade(gpu)
    leaf(gpu)
