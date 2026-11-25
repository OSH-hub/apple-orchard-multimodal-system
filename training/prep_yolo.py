"""고정 분할(splits/*.csv)로 YOLO 학습용 폴더를 만든다. 서버에서 실행한다.

입력: ~/apple_p3/data (원자료 사본), ~/apple_p3/splits (고정 분할 CSV)
출력: ~/apple_p3/yolo/{optima, erwiam_primary, erwiam_within}/{images,labels}/{train,val,test} 와 data.yaml

원본 라벨은 고치지 않는다. 영상 밖으로 나간 상자 1개만 파생 라벨에서 영상 경계로 자른다(split_lock.json label_rules).
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path.home() / "apple_p3"
DATA, SPLITS, OUT = ROOT / "data", ROOT / "splits", ROOT / "yolo"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clip_label(text: str) -> tuple[str, int]:
    """YOLO 라벨 줄을 영상 경계로 자른다. 바뀐 줄 수를 함께 돌려준다."""
    out, changed = [], 0
    for line in text.splitlines():
        p = line.split()
        if len(p) != 5:
            continue
        c, cx, cy, w, h = p[0], *map(float, p[1:])
        x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        nx1, ny1, nx2, ny2 = max(0.0, x1), max(0.0, y1), min(1.0, x2), min(1.0, y2)
        # 소수 여섯째 자리 반올림으로 생긴 1e-4 이하의 초과는 원본 그대로 둔다
        if max(nx1 - x1, ny1 - y1, x2 - nx2, y2 - ny2) > 1e-4:
            changed += 1
            line = f"{c} {(nx1 + nx2) / 2:.6f} {(ny1 + ny2) / 2:.6f} {nx2 - nx1:.6f} {ny2 - ny1:.6f}"
        out.append(line)
    return "\n".join(out) + ("\n" if out else ""), changed


def build(name: str, items: list[tuple[Path, str, str, str]], names: list[str]) -> dict:
    """items: (영상 경로, 라벨 텍스트, 분할, 기대 SHA-256)"""
    base = OUT / name
    if base.exists():
        shutil.rmtree(base)
    stat = {}
    for img, label, split, digest in items:
        if split not in ("train", "val", "test"):
            continue
        assert sha(img) == digest, img
        (base / "images" / split).mkdir(parents=True, exist_ok=True)
        (base / "labels" / split).mkdir(parents=True, exist_ok=True)
        (base / "images" / split / img.name).symlink_to(img)
        (base / "labels" / split / (img.stem + ".txt")).write_text(label, encoding="utf-8")
        s = stat.setdefault(split, {"images": 0, "boxes": 0, "empty": 0})
        s["images"] += 1
        n = len(label.splitlines())
        s["boxes"] += n
        s["empty"] += n == 0
    yaml = [f"path: {base}", "train: images/train", "val: images/val", "test: images/test", "names:"]
    yaml += [f"  {i}: {n}" for i, n in enumerate(names)]
    (base / "data.yaml").write_text("\n".join(yaml) + "\n", encoding="utf-8")
    return stat


def optima() -> dict:
    src = DATA / "optima"
    items = []
    for r in csv.DictReader(open(SPLITS / "optima_apple_scab_rgb.csv", encoding="utf-8")):
        label, changed = clip_label((src / r["label"]).read_text(encoding="utf-8"))
        assert changed == 0 and len(label.splitlines()) == int(r["label_boxes"]), r["image"]
        items.append((src / r["image"], label, r["split"], r["image_sha256"]))
    return {"optima": build("optima", items, ["apple_scab"])}


def erwiam() -> dict:
    ex = DATA / "erwiam" / "extracted"
    if not ex.exists():
        with zipfile.ZipFile(DATA / "erwiam" / "ERWIAM dataset.zip") as z:
            z.extractall(ex)
    base = ex / "ERWIAM dataset"
    rows = list(csv.DictReader(open(SPLITS / "erwiam_fireblight_detection.csv", encoding="utf-8")))
    clipped, out = [], {}
    for col, name in (("split", "erwiam_primary"), ("split_within_visit", "erwiam_within")):
        items = []
        for r in rows:
            img = base / "Images" / Path(r["image"]).name
            raw = (base / "Labels" / Path(r["label"]).name).read_text(encoding="utf-8")
            label, changed = clip_label(raw)
            if changed and col == "split":
                clipped.append({"image": img.name, "lines": changed})
            # 목록의 bbox_count는 영상 밖 상자를 세지 않았다. 잘라 넣은 줄만큼 더한다.
            assert len(label.splitlines()) == int(r["bbox_count"]) + changed, r["image"]
            items.append((img, label, r[col], r["image_sha256"]))
        out[name] = build(name, items, ["FLOWER", "SHOOT_", "MAYBE_", "LEAF__"])
    out["erwiam_clipped_labels"] = clipped
    return out


if __name__ == "__main__":
    report = {**optima(), **erwiam()}
    (OUT / "prep_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
