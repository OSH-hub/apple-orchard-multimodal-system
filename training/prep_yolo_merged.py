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
