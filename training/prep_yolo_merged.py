"""ERWIAM 2클래스(FLOWER, SYMPTOM) 자료를 만든다. 평가프로토콜 4-2절의 보조 지표용.

서버에서 실행: python prep_yolo_merged.py
~/apple_p3/yolo/{erwiam_primary,erwiam_within} → {..}_merged. 영상은 링크, 라벨은 클래스 번호만 바꾼다
(0 FLOWER 그대로, 1 SHOOT_·2 MAYBE_·3 LEAF__ → 1 SYMPTOM). 상자와 분할은 건드리지 않는다.
"""
from pathlib import Path

ROOT = Path.home() / "apple_p3" / "yolo"
for ds in ("erwiam_primary", "erwiam_within"):
    src, dst = ROOT / ds, ROOT / f"{ds}_merged"
    n_img = n_box = 0
    for part in ("train", "val", "test"):
        (dst / "images" / part).mkdir(parents=True, exist_ok=True)
        (dst / "labels" / part).mkdir(parents=True, exist_ok=True)
        for p in sorted((src / "images" / part).iterdir()):
            a = dst / "images" / part / p.name
            if not a.exists():
                a.symlink_to(p.resolve())
            lines = (src / "labels" / part / (p.stem + ".txt")).read_text(encoding="utf-8").splitlines()
            out = []
            for line in lines:
                c, rest = line.split(" ", 1)
                assert c in "0123"
                out.append(("0" if c == "0" else "1") + " " + rest)
            (dst / "labels" / part / (p.stem + ".txt")).write_text("\n".join(out) + ("\n" if out else ""), encoding="utf-8")
            n_img += 1; n_box += len(out)
    (dst / "data.yaml").write_text(f"path: {dst}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                                   "names:\n  0: FLOWER\n  1: SYMPTOM\n", encoding="utf-8")
    print(ds, "images", n_img, "boxes", n_box)
