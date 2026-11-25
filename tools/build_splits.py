"""P3 그룹 분할 고정 (docs/평가프로토콜.md 4절).

원자료와 기존 감사 기록은 읽기만 한다. 결과는 splits/ 아래 CSV와 split_lock.json에 쓴다.
같은 입력이면 같은 결과가 나온다(난수 대신 SHA-256 순서를 쓴다).

실행: python tools/build_splits.py
"""
from __future__ import annotations

import collections as C
import csv
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
NAS = Path(r"RAW_DATA_ROOT")
JANGSU_MANIFEST = PROJECT.parent / "data" / "splits" / "manifest.csv"
OUT = PROJECT / "splits"
SEED = "P3-split-lock-20261123"
TARGET = (0.70, 0.85)  # 누적 비율: 학습 < 0.70 <= 검증 < 0.85 <= 시험


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hkey(text: str) -> str:
    return hashlib.sha256(f"{SEED}|{text}".encode("utf-8")).hexdigest()


def assign_ordered(groups: list[tuple[str, int]]) -> dict[str, str]:
    """순서가 정해진 (그룹, 크기) 목록을 누적 중간점 기준으로 학습/검증/시험에 배정."""
    total = sum(n for _, n in groups)
    out, before = {}, 0
    for gid, n in groups:
        mid = (before + n / 2) / total
        out[gid] = "train" if mid < TARGET[0] else "val" if mid < TARGET[1] else "test"
        before += n
    return out


def assign_hashed(sizes: dict[str, int]) -> dict[str, str]:
    return assign_ordered(sorted(sizes.items(), key=lambda kv: hkey(kv[0])))


class UnionFind:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def write_csv(name: str, rows: list[dict]) -> dict:
    path = OUT / name
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return {"file": f"splits/{name}", "rows": len(rows), "sha256": sha_file(path)}


def leakage(rows: list[dict], group_col: str, split_col: str = "split") -> int:
    seen = C.defaultdict(set)
    for r in rows:
        if r[split_col] in ("train", "val", "test"):
            seen[r[group_col]].add(r[split_col])
    return sum(1 for s in seen.values() if len(s) > 1)


def counts(rows: list[dict], split_col: str = "split") -> dict:
    return dict(sorted(C.Counter(r[split_col] for r in rows).items()))


# --------------------------------------------------------------------------- OPTIMA
def optima() -> dict:
    src = NAS / "optima" / "rgb_pair_inventory.csv"
    inv = list(csv.DictReader(open(src, encoding="utf-8-sig")))
    for r in inv:
        r["t"] = dt.datetime.fromisoformat(r["capture_time_from_filename"])
    inv.sort(key=lambda r: r["t"])
    gap = 10.0
    burst, prev = 0, None
    for r in inv:
        if prev is not None and (r["t"] - prev).total_seconds() > gap:
            burst += 1
        r["burst"] = f"{r['t']:%Y%m%d}_B{burst:03d}"
        prev = r["t"]
    assign = {}
    for day in sorted({r["t"].date() for r in inv}):
        sizes = C.Counter(r["burst"] for r in inv if r["t"].date() == day)
        assign.update(assign_ordered(sorted(sizes.items())))
    rows = [{
        "image": r["image"], "label": r["label"], "capture_time": r["capture_time_from_filename"],
        "group_id": r["burst"], "provider_split": r["provider_split"],
        "label_boxes": r["label_boxes"], "image_sha256": r["image_sha256"], "split": assign[r["burst"]],
    } for r in inv]
    boxes = C.Counter()
    for r in rows:
        boxes[r["split"]] += int(r["label_boxes"])
    # 분할 경계에서 인접 묶음 사이의 최소 시간 간격(초)
    edge = min((b["t"] - a["t"]).total_seconds() for a, b in zip(inv, inv[1:])
               if assign[a["burst"]] != assign[b["burst"]] and a["t"].date() == b["t"].date())
    return {
        "dataset": "optima_apple_scab_rgb", "task": "병반 탐지(경계상자, 1클래스)",
        "source_inventory": {"file": str(src), "sha256": sha_file(src)},
        "group_unit": f"촬영 묶음: 파일명 촬영 시각의 간격이 {gap:g}초를 넘으면 새 묶음",
        "rule": "촬영일(2021-05-27, 2021-06-10)마다 묶음을 시간순으로 정렬하고 누적 영상 비율의 중간점이 0.70 미만이면 학습, 0.85 미만이면 검증, 나머지는 시험. 제공 분할은 쓰지 않는다.",
        "groups": len(set(assign)), "images": counts(rows), "boxes": dict(sorted(boxes.items())),
        "groups_crossing_splits": leakage(rows, "group_id"),
        "min_seconds_between_adjacent_splits": edge,
        "limits": ["촬영 간격 분포는 연속적이어서 10초 기준은 자연 공백이 아니다. 분할 경계 네 곳의 간격은 11.3, 114.8, 53.1, 10.8초다.",
                   "두 촬영일·한 과원의 자료다. 시험셋은 같은 촬영 회차의 뒤쪽 구간이며 다른 과원이나 다른 해에 대한 일반화를 뜻하지 않는다.",
                   "빈 라벨 영상이 없어 정상 영상에서의 오탐은 이 자료로 평가하지 않는다."],
        "output": write_csv("optima_apple_scab_rgb.csv", rows),
    }


# --------------------------------------------------------------------------- ERWIAM
ERWIAM_VISIT = {
    "20210526_KGH": "V1_20210526-27_KGH", "20210527_KGH": "V1_20210526-27_KGH",
    "20210609_QLB": "V2_20210609_QLB", "20210701_KGH": "V3_20210701_KGH",
    "20220504_UNKNOWN": "V4_20220504_QLB", "20220504_QLB": "V4_20220504_QLB",
    "20220622_KGH": "V5_20220622_KGH", "20220912_DD": "B1_20220912_DD_background",
    "20230408_DD": "B2_20230428_DD_background", "20230428_DD": "B2_20230428_DD_background",
}
ERWIAM_PRIMARY = {
    "V1_20210526-27_KGH": "train", "V2_20210609_QLB": "train", "V3_20210701_KGH": "train",
    "V4_20220504_QLB": "val", "V5_20220622_KGH": "test",
    "B1_20220912_DD_background": "val", "B2_20230428_DD_background": "test",
}
ERWIAM_CLASSES = {"0": "FLOWER", "1": "SHOOT_", "2": "MAYBE_", "3": "LEAF__"}


def erwiam() -> dict:
    src = NAS / "erwiam" / "image_label_inventory.json"
    inv = json.load(open(src, encoding="utf-8"))
    big = [r for r in inv if ERWIAM_VISIT[r["date_site_group"]] == "V5_20220622_KGH"]
    assert all(r.get("capture_minute_group") for r in big)
    # 묶음 이름 예: 20220622_1135_KGH_Canon_EOS_90D → 촬영 분(HHMM)으로 묶는다(기기와 무관하게 같은 분은 한 묶음)
    minute = {r["image"]: "V5_" + r["capture_minute_group"].split("_")[1] for r in big}
    # 방문 내 보조 분할: EXIF 시각순으로 놓고 60초를 넘는 촬영 공백 가운데
    # 누적 영상 비율이 0.70, 0.85에 가장 가까운 두 곳을 경계로 쓴다.
    def exif(r):
        return dt.datetime.strptime(r["capture_metadata"][0]["DateTimeOriginal"], "%Y:%m:%d_%H:%M:%S")
    big.sort(key=lambda r: (exif(r), r["image"]))
    gaps = [(i + 1, (exif(b) - exif(a)).total_seconds()) for i, (a, b) in enumerate(zip(big, big[1:]))
            if (exif(b) - exif(a)).total_seconds() > 60]
    cuts = [min(gaps, key=lambda g: abs(g[0] / len(big) - t)) for t in TARGET]
    assert cuts[0][0] < cuts[1][0]
    within_img = {r["image"]: "train" if i < cuts[0][0] else "val" if i < cuts[1][0] else "test" for i, r in enumerate(big)}
    cut_info = [{"before": f"{exif(big[i - 1]):%H:%M:%S}", "after": f"{exif(big[i]):%H:%M:%S}", "gap_seconds": g,
                 "cumulative_fraction": round(i / len(big), 3)} for i, g in cuts]
    rows = []
    for r in sorted(inv, key=lambda r: r["image"]):
        visit = ERWIAM_VISIT[r["date_site_group"]]
        primary = ERWIAM_PRIMARY[visit]
        if visit == "V5_20220622_KGH":
            secondary, sub = within_img[r["image"]], minute[r["image"]]
        else:
            secondary, sub = ("train" if visit.startswith("V") else primary), visit
        cc = r["class_counts"]
        rows.append({
            "image": r["image"], "label": r["label"], "visit_group": visit, "minute_group": sub,
            "site": visit.split("_")[2], "empty_label": int(r["empty_label"]), "bbox_count": r["bbox_count"],
            **{f"n_{ERWIAM_CLASSES[k]}": cc.get(k, 0) for k in ERWIAM_CLASSES},
            "image_sha256": r["sha256"], "split": primary, "split_within_visit": secondary,
        })

    def boxes(col):
        out = C.defaultdict(C.Counter)
        for r in rows:
            for name in ERWIAM_CLASSES.values():
                out[r[col]][name] += r[f"n_{name}"]
        return {k: dict(v) for k, v in sorted(out.items())}

    return {
        "dataset": "erwiam_fireblight_detection", "task": "화상병 증상 탐지(경계상자, 4클래스: FLOWER, SHOOT_, MAYBE_, LEAF__)",
        "source_inventory": {"file": str(src), "sha256": sha_file(src)},
        "image_source": "원본 'ERWIAM dataset.zip'에서 읽는다(1,698장 모두 목록의 SHA-256과 일치). raw/ 부분 전개본에는 0바이트 영상이 2장 있어 쓰지 않는다.",
        "group_unit": "EXIF 촬영일 기준 방문(증상 5회, 배경 2회). 2021-05-26/27 KGH는 한 방문, 2023년 배경 72장은 2023-04-28 한 방문.",
        "primary": {
            "column": "split",
            "rule": "방문 단위 시간순 분할. 학습: 2021년 세 방문(KGH 2회, QLB 1회). 검증: 2022-05-04 QLB + 배경 2022-09-12. 시험: 2022-06-22 KGH + 배경 2023-04-28. 배경 영상은 학습에 넣지 않고 오탐 평가에만 쓴다.",
            "images": counts(rows), "boxes_by_class": boxes("split"),
            "visits_crossing_splits": leakage(rows, "visit_group"),
        },
        "secondary_within_visit": {
            "column": "split_within_visit",
            "rule": "보조 분할. 2022-06-22 KGH 방문 1,219장을 EXIF 시각순으로 놓고, 60초를 넘는 촬영 공백 가운데 누적 영상 비율이 0.70과 0.85에 가장 가까운 두 곳에서 나눈다. 나머지 증상 방문 네 번은 학습에 넣는다. 배경은 주 분할과 같다.",
            "boundaries": cut_info,
            "images": counts(rows, "split_within_visit"), "boxes_by_class": boxes("split_within_visit"),
            "minute_groups_crossing_splits": leakage([r for r in rows if r["visit_group"] == "V5_20220622_KGH"], "minute_group", "split_within_visit"),
            "note": "같은 방문 안의 분할이므로 새 방문에 대한 일반화 결과로 보고하지 않는다. 주 분할 결과와 별도 표로 둔다.",
        },
        "label_rules": ["MAYBE_는 별도 클래스로 유지한다.",
                        "20220504_CanonEOS90D_QLB_0050 14행의 영상 밖 상자는 파생 라벨에서만 영상 경계로 자른다.",
                        "빈 라벨은 화상병 증상 부재 표시이며 무병 확진이 아니다."],
        "limits": ["배경 87장은 모두 Dresden-Pillnitz에서 촬영되어 장소와 클래스가 겹친다. 배경 오탐률은 장소 차이와 분리되지 않는다.",
                   "검증·시험의 배경 촬영일은 증상 시험 방문보다 늦다. 배경은 음성 평가 전용이어서 시간 순서 조건을 적용하지 않았다.",
                   "주 분할의 학습 영상은 346장으로 시험(1,219장)보다 적다. 시간 역방향 분할(2022년 학습, 2021년 시험)과 과원 제외 분할(QLB 시험, FLOWER 상자 없음)은 검토 후 쓰지 않기로 했다.",
                   "주 분할의 검증 방문(2022-05-04 QLB)에는 FLOWER 상자가 없다. FLOWER의 신뢰도 임계값은 검증셋에서 정할 수 없으므로 전 클래스 공통 임계값을 쓴다."],
        "output": write_csv("erwiam_fireblight_detection.csv", rows),
    }


# --------------------------------------------------------------------------- PlantVillage
def plantvillage() -> dict:
    src = NAS / "plantvillage_apple" / "manifest.csv"
    inv = list(csv.DictReader(open(src, encoding="utf-8-sig")))
    uf = UnionFind()
    by_sha = C.defaultdict(list)
    for r in inv:
        if r["leaf_id_status"] == "official_leaf_map":
            uf.find(r["leaf_id"])
            by_sha[r["sha256"]].append(r["leaf_id"])
    merged = 0
    for ids in by_sha.values():
        for other in ids[1:]:
            if uf.find(ids[0]) != uf.find(other):
                merged += 1
            uf.union(ids[0], other)
    gclass = C.defaultdict(set)
    gsize = C.Counter()
    for r in inv:
        if r["leaf_id_status"] == "official_leaf_map":
            g = uf.find(r["leaf_id"])
            gclass[g].add(r["class"])
            gsize[g] += 1
    mixed = [g for g, c in gclass.items() if len(c) > 1]
    assign = {}
    for cls in sorted({c for cs in gclass.values() for c in cs}):
        assign.update(assign_hashed({g: n for g, n in gsize.items() if min(gclass[g]) == cls}))
    rows = []
    for r in sorted(inv, key=lambda r: r["relative_path"]):
        ok = r["leaf_id_status"] == "official_leaf_map"
        g = uf.find(r["leaf_id"]) if ok else ""
        rows.append({"relative_path": r["relative_path"], "class": r["class"], "group_id": g,
                     "official_split": r["official_split"], "sha256": r["sha256"],
                     "split": assign[g] if ok else "excluded_unresolved_leaf"})
    table = C.defaultdict(C.Counter)
    for r in rows:
        table[r["split"]][r["class"]] += 1
    used = [r for r in rows if r["group_id"]]
    return {
        "dataset": "plantvillage_apple_rgb", "task": "사과 잎 병해 분류(3클래스: 검은별무늬병, 붉은별무늬병, 정상)",
        "source_inventory": {"file": str(src), "sha256": sha_file(src)},
        "group_unit": "공식 leaf-map의 잎 ID. 같은 SHA-256 영상이 서로 다른 잎 ID에 있으면 한 묶음으로 합친다.",
        "rule": "클래스별로 잎 묶음을 SHA-256(시드|묶음 ID) 순으로 정렬해 누적 영상 비율 0.70/0.85 지점에서 학습/검증/시험으로 나눈다. 검은썩음병 621장은 잎 ID가 없어 제외한다.",
        "groups": len(gsize), "groups_merged_by_duplicate_hash": merged, "groups_with_mixed_class": len(mixed),
        "images_by_split_and_class": {k: dict(v) for k, v in sorted(table.items())},
        "groups_crossing_splits": leakage(used, "group_id"),
        "exact_hash_crossing_splits": leakage(used, "sha256"),
        "limits": ["통제된 배경의 잎 사진이다. 현장 성능으로 확대하지 않는다.",
                   "검은썩음병을 뺀 3클래스 과제이며 공식 4클래스 결과와 직접 비교하지 않는다."],
        "output": write_csv("plantvillage_apple_rgb.csv", rows),
    }


# --------------------------------------------------------------------------- 착색 3단계
def dhash(path: Path) -> int:
    with Image.open(path) as im:
        px = list(im.convert("L").resize((9, 8), Image.LANCZOS).tobytes())
    bits = 0
    for y in range(8):
        for x in range(8):
            bits = (bits << 1) | (px[y * 9 + x] > px[y * 9 + x + 1])
    return bits


def multistage() -> dict:
    base = NAS / "additional_growth" / "multistage_color" / "extracted" / "dataset" / "dataset"
    near = 4
    items = []
    for part in ("train", "test"):
        ann = json.load(open(base / part / f"{part}.json", encoding="utf-8"))
        for v in ann.values():
            p = base / part / v["filename"]
            labels = C.Counter()
            for reg in v["regions"]:
                attr = reg.get("region_attributes", {})
                name = (attr.get("name") or attr.get("Name") or "").strip()
                labels[name or "UNLABELLED"] += 1
            items.append({"image": f"dataset/{part}/{v['filename']}", "provider_split": part,
                          "sha": sha_file(p), "dh": dhash(p), "labels": labels})
    uf = UnionFind()
    first = {}
    for it in items:
        uf.find(it["image"])
        if it["sha"] in first:
            uf.union(first[it["sha"]], it["image"])
        first.setdefault(it["sha"], it["image"])
    pairs = 0
    for i, a in enumerate(items):
        for b in items[i + 1:]:
            if a["sha"] != b["sha"] and bin(a["dh"] ^ b["dh"]).count("1") <= near:
                uf.union(a["image"], b["image"])
                pairs += 1
    gsize = C.Counter(uf.find(it["image"]) for it in items)
    assign = assign_hashed(dict(gsize))
    rows, regions = [], C.defaultdict(C.Counter)
    for it in sorted(items, key=lambda x: x["image"]):
        g = uf.find(it["image"])
        regions[assign[g]].update(it["labels"])
        rows.append({"image": it["image"], "provider_split": it["provider_split"],
                     "group_id": hashlib.sha256(g.encode()).hexdigest()[:12],
                     "n_immature": it["labels"].get("immature apple", 0),
                     "n_semi_mature": it["labels"].get("semi-mature apple", 0),
                     "n_mature": it["labels"].get("mature apple", 0),
                     "n_unlabelled": it["labels"].get("UNLABELLED", 0),
                     "image_sha256": it["sha"], "dhash64": f"{it['dh']:016x}", "split": assign[g]})
    return {
        "dataset": "apple_multistage_color", "task": "과실 분할·착색 3단계(미숙·중간·성숙), 과실(영역) 단위 평가",
        "group_unit": f"같은 SHA-256 영상, 그리고 64비트 dHash 해밍 거리 {near} 이하인 영상을 한 묶음으로 합친다.",
        "rule": "묶음을 SHA-256(시드|묶음) 순으로 정렬해 누적 영상 비율 0.70/0.85 지점에서 나눈다. 제공 train/test는 쓰지 않는다.",
        "images": counts(rows), "groups": len(gsize), "groups_with_more_than_one_image": sum(1 for n in gsize.values() if n > 1),
        "near_duplicate_pairs_joined": pairs,
        "regions_by_split_and_label": {k: dict(v) for k, v in sorted(regions.items())},
        "groups_crossing_splits": leakage(rows, "group_id"),
        "exact_hash_crossing_splits": leakage(rows, "image_sha256"),
        "label_rules": ["라벨 앞뒤 공백·줄바꿈은 파생 라벨에서만 정리한다.", "클래스 이름이 없는 영역 1개는 학습·평가에서 제외한다."],
        "limits": ["나무·과원·촬영일 식별자가 없다. 묶음은 영상 유사도로만 만들었으므로 같은 나무의 다른 사진이 분할을 넘을 수 있다.",
                   "착색 단계는 BBCH 생육단계가 아니다."],
        "output": write_csv("apple_multistage_color.csv", rows),
    }


# --------------------------------------------------------------------------- ECOPOM
def ecopom() -> dict:
    base = NAS / "additional_growth" / "ecopom_growth_10687504" / "extracted" / "ECOPOM-OpenAcces_RGBD_apple_dataset-5c61135"
    stems = sorted(p.relative_to(base).as_posix() for p in (base / "dataset").rglob("*.json"))
    dates = sorted({s.split("/")[3] for s in stems})
    n = len(dates)
    cut = (round(n * TARGET[0]), round(n * TARGET[1]))
    temporal = {d: "train" if i < cut[0] else "val" if i < cut[1] else "test" for i, d in enumerate(dates)}
    rows = [{"annotation": s, "distance": s.split("/")[1], "view": s.split("/")[2], "date": s.split("/")[3],
             "tree": s.split("/")[4].removesuffix(".json"),
             "tree_fold": s.split("/")[4].removesuffix(".json"), "split_temporal": temporal[s.split("/")[3]]} for s in stems]
    gt = base / "data" / "ground_truth_data.csv"
    fruit = C.Counter(r["plant"] for r in csv.DictReader(open(gt, encoding="utf-8-sig"), delimiter=";"))
    return {
        "dataset": "ecopom_rgbd_growth", "task": "같은 과실의 직경·직경 변화(RGB, 깊이, RGB+깊이)",
        "source_inventory": {"file": str(gt), "sha256": sha_file(gt)},
        "group_unit": "나무(P1, P2)와 촬영일(17일). 과실 24개는 나무에 속한다.",
        "rule": f"(1) 나무 제외 교차검증: tree_fold 열의 나무를 번갈아 시험으로 둔다(2겹). (2) 시간 전방 평가: 촬영일 순서로 앞 {cut[0]}일 학습, 다음 {cut[1]-cut[0]}일 검증, 마지막 {n-cut[1]}일 시험.",
        "triplets": len(rows), "by_tree": dict(C.Counter(r["tree"] for r in rows)),
        "temporal": counts(rows, "split_temporal"), "temporal_dates": temporal, "fruit_per_plant_in_reference": dict(fruit),
        "limits": ["독립 단위는 나무 2그루·과실 24개다. 영상 102조를 독립 표본으로 세지 않는다.",
                   "시간 전방 평가는 같은 과실의 뒤 시점 예측이며 새 나무 일반화가 아니다.",
                   "고정 v1.1.0 직경표(감소 전이 46개, 결측 2개)를 정답으로 쓴다."],
        "output": write_csv("ecopom_rgbd_growth.csv", rows),
    }


# --------------------------------------------------------------------------- 열·LiDAR 생장
def thermal() -> dict:
    src = NAS / "additional_growth" / "thermal_growth_10792723" / "readiness_audit.json"
    audit = json.load(open(src, encoding="utf-8"))
    trees = audit["tree_keys"]
    rows = [{"tree_key": t, "block": t.split("_")[0], "tree_fold": i} for i, t in enumerate(sorted(trees))]
    return {
        "dataset": "apple_thermal_lidar_growth_subset", "task": "과실 직경·온도와 기상의 연결 검증",
        "source_inventory": {"file": str(src), "sha256": sha_file(src)},
        "group_unit": "나무(7그루, 블록 A 3·B 3·C 1). 과실 84개와 4개 날짜의 336관측은 나무에 속한다.",
        "rule": "나무 제외 교차검증 7겹(tree_fold). 블록 C는 나무가 1그루라 블록 제외 평가는 A/B 두 블록에서만 보조로 수행한다.",
        "trees": len(rows), "blocks": dict(C.Counter(r["block"] for r in rows)),
        "limits": ["관측일이 4일뿐이어서 시간 분할은 두지 않는다.", "나무 7그루의 교차검증 구간은 넓게 나온다."],
        "output": write_csv("apple_thermal_lidar_growth_subset.csv", rows),
    }


# --------------------------------------------------------------------------- 꽃 온도·기상
def flower() -> dict:
    base = NAS / "flower_micrometeorology"
    days = {}
    for fn in ("Weather_Station_Data.csv", "Thermocouple_Data.csv", "Thermal_Imagery_Data.csv"):
        d = C.Counter(r["Date"][:10] for r in csv.DictReader(open(base / fn, encoding="utf-8-sig"), delimiter=";"))
        days[fn] = d
    tc19 = sorted(d for d in days["Thermocouple_Data.csv"] if d.startswith("2019"))
    cut = tc19[len(tc19) // 2]
    def part(day):
        return "train" if day < "2019-01-01" else "val" if day < cut else "test"
    rows = []
    for fn, d in days.items():
        for day in sorted(d):
            rows.append({"table": fn, "date": day, "rows": d[day], "split": part(day)})
    summary = {fn: dict(sorted(C.Counter({s: sum(r["rows"] for r in rows if r["table"] == fn and r["split"] == s)
                                          for s in ("train", "val", "test")}).items())) for fn in days}
    return {
        "dataset": "apple_flower_micrometeorology", "task": "센서 시계열 처리·꽃 온도 예측(LSTM과 단순 기준 모델)",
        "group_unit": "관측일. 2018년과 2019년 관측 기간은 서로 다른 계절로 취급한다.",
        "rule": f"2018년 관측은 학습, 2019년은 열전대 관측일의 중앙일({cut})을 경계로 앞쪽은 검증, 그날부터는 시험. 세 표에 같은 경계를 쓴다. 시퀀스는 분할과 계절 경계를 넘지 않게 만든다.",
        "thermocouple_2019_days": len(tc19), "rows_by_table_and_split": summary,
        "limits": ["열영상 온도 723행은 2019년 173개 꽃의 반복 측정이며 2018년 학습 구간에는 없다. 예측 목표는 열전대 온도로 둔다.","한 과원의 두 계절이다."],
        "output": write_csv("apple_flower_micrometeorology.csv", rows),
    }


# --------------------------------------------------------------------------- 장수
def jangsu() -> dict:
    stat = C.defaultdict(lambda: {"rows": 0, "grade": C.Counter(), "kind": set(), "trees": set(), "dates": set()})
    for r in csv.DictReader(open(JANGSU_MANIFEST, encoding="utf-8-sig")):
        s = stat[r["pos"]]
        s["rows"] += 1
        s["grade"][r["grade"]] += 1
        s["kind"].add(r["kind"])
        s["trees"].add((r["kind"], r["tree"]))
        s["dates"].add(r["date"])
    order = sorted(stat, key=hkey)
    fold = {f: i % 5 for i, f in enumerate(order)}
    name = {0: "train", 1: "train", 2: "train", 3: "val", 4: "test"}
    rows = [{"farm": f, "farm_fold": fold[f], "split": name[fold[f]], "image_rows": stat[f]["rows"],
             "cultivars": "+".join(sorted(stat[f]["kind"])), "trees": len(stat[f]["trees"]), "dates": len(stat[f]["dates"]),
             **{f"grade_{g}": stat[f]["grade"].get(g, 0) for g in "ABC"}} for f in sorted(stat)]
    kinds = C.defaultdict(set)
    for r in rows:
        kinds[r["split"]].update(r["cultivars"].split("+"))
    return {
        "dataset": "aihub_jangsu_apple", "task": "영상·센서가 연결된 당도 등급 분류(영상 단독, 센서 단독, 융합)",
        "source_inventory": {"file": str(JANGSU_MANIFEST), "sha256": sha_file(JANGSU_MANIFEST)},
        "group_unit": "과원 위치 코드(15곳). 센서값이 과원·날짜 단위이므로 과원을 통째로 나눈다.",
        "rule": "과원을 SHA-256(시드|과원 코드) 순으로 정렬해 5겹(farm_fold)에 차례로 넣는다. 주 평가는 과원 제외 5겹 교차검증이다: k겹이 시험일 때 (k+1) mod 5 겹이 검증, 나머지 세 겹이 학습. 모델·임계값은 각 회차의 검증 겹에서만 정하고 다섯 시험 겹의 예측을 합쳐 과원 단위로 재표집한다. split 열(0~2겹 학습, 3겹 검증, 4겹 시험)은 개발·점검용 단일 분할이다. 영상행은 pos 열로 연결한다.",
        "primary_evaluation": "farm_excluded_5fold_cv",
        "sensor_vectors_by_fold": {str(k): sum(len({(f, d) for d in stat[f]["dates"]}) for f in stat if fold[f] == k) for k in range(5)},
        "sensor_rule": "센서값은 영상행에 기록된 값을 그대로 쓰며 수정·통합하지 않는다. F15의 2021-09-12에는 두 벡터가 있다(HR 영상행 7,123개와 174개). 174개 쪽 값은 같은 날 F15 HJ 영상행의 값과 같다.",
        "farms": counts(rows), "image_rows": {s: sum(r["image_rows"] for r in rows if r["split"] == s) for s in ("train", "val", "test")},
        "cultivars_by_split": {k: sorted(v) for k, v in sorted(kinds.items())},
        "cultivars_missing_from_train": sorted(set().union(*kinds.values()) - kinds["train"]),
        "limits": ["과원·날짜 조합은 153개, 고유 센서벡터도 153개다(F15의 2021-09-12에 두 벡터가 있고, F02와 F12는 2021-10-24에 같은 벡터를 가진다. 두 과원은 같은 겹이다). 영상행 426,951개를 독립 센서 관측으로 세지 않는다.",
                   "단일 분할의 시험은 과원 3곳·과원·날짜 24개뿐이어서 융합 비교의 주 평가로 쓰지 않는다.",
                   "P1의 나무 제외 분할과 다른 분할이다. P1 결과와 수치를 직접 비교하지 않는다."],
        "output": write_csv("aihub_jangsu_apple_farms.csv", rows),
    }


def main() -> int:
    OUT.mkdir(exist_ok=True)
    datasets = [f() for f in (optima, erwiam, plantvillage, multistage, ecopom, thermal, flower, jangsu)]
    lock = {
        "locked": "2026-11-23", "seed": SEED, "protocol": "docs/평가프로토콜.md 4절",
        "generator": {"file": "tools/build_splits.py", "sha256": sha_file(Path(__file__))},
        "state": "모델 학습 전에 고정. 이 시점까지 어떤 모델도 학습하지 않았고 시험 분할의 예측 성능을 본 적이 없다.",
        "target_fractions": {"train": TARGET[0], "val": round(TARGET[1] - TARGET[0], 2), "test": round(1 - TARGET[1], 2)},
        "active_learning": {
            "applies_to": ["plantvillage_apple_rgb (분류, split 열)", "erwiam_fireblight_detection (탐지, 보조 분할 split_within_visit 열)"],
            "pool": "각 자료의 학습 분할. 검증·시험 분할은 후보에서 제외. ERWIAM은 주 분할 학습이 346장(초기 69장)이어서 보조 분할 학습분을 후보로 쓰며, 결과는 같은 방문 안의 평가로 보고한다.",
            "initial_labelled_fraction": 0.20, "round_budget_fraction": 0.15, "rounds": 2,
            "unit": "PlantVillage는 잎 묶음 단위로 뽑고 예산은 영상 수로 센다. ERWIAM은 학습 방문 영상 58장에 촬영 시각이 없어 묶음을 만들 수 없으므로 영상 단위로 뽑는다. 초기 집합은 SHA-256(시드|실험 시드|묶음 또는 영상 ID) 순으로 정한다.",
            "seeds": [0, 1, 2], "control": "같은 초기 집합·예산·학습 횟수의 무작위 선정",
        },
        "not_split": {
            "gala_fixed_iot_rgb": "정답이 없어 플랫폼 재생 입력으로만 쓴다.",
            "basf_scab_trials": "계절 단위 보조 분석 자료. 모델 학습·시험 분할을 두지 않는다.",
            "fireblight_temporal_r6amn3": "주석 배치와 식물 단위 묶음 감사가 끝나지 않았다. 감사 후 식물 단위로 분할한다.",
            "disease_3_to_7_day_forecasting": "not_evaluable. 영상·센서·개체별 발병일이 연결된 자료가 없다.",
        },
        "review_20261123": {
            "cross_split_near_duplicates": "dHash 해밍 거리 6 이하(PlantVillage는 4 이하)로 분할을 넘는 쌍: OPTIMA 504장 0쌍, ERWIAM 1,698장 주·보조 분할 0쌍, PlantVillage 2,550장 0쌍.",
            "changes": ["ERWIAM 보조 분할 경계를 60초 초과 촬영 공백으로 옮김(이전 경계 간격 19초, 6초).",
                        "탐지 액티브러닝 후보를 ERWIAM 보조 분할 학습분으로 옮기고 선정 단위를 영상으로 명시.",
                        "ERWIAM 영상은 원본 zip에서 읽도록 명시.",
                        "장수 융합 비교의 주 평가를 과원 제외 5겹 교차검증으로 지정하고 센서값 사용 규칙을 고정."],
            "state": "재고정 시점에도 학습한 모델은 없다.",
        },
        "datasets": datasets,
    }
    path = OUT / "split_lock.json"
    path.write_text(json.dumps(lock, ensure_ascii=False, indent=2), encoding="utf-8")
    for d in datasets:
        print(json.dumps({k: v for k, v in d.items() if k not in ("limits", "label_rules", "rule", "group_unit")}, ensure_ascii=False))
    print("lock sha256", sha_file(path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
