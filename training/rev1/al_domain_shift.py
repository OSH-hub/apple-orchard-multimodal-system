from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import al_classification as ac
import al_classification_strategies as st

ROOT = Path.home() / "apple_p3"
PP = ROOT / "data" / "pp2020"
OUT = ROOT / "runs" / "rev1_al_domain"
MAP = {"scab": "Apple___Apple_scab", "rust": "Apple___Cedar_apple_rust", "healthy": "Apple___healthy"}
BUDGET, ROUNDS = 40, 4
ARMS = ("uncertainty", "random", "margin", "coreset", "badge")


def target_rows():
    small = PP / "small256"
    small.mkdir(exist_ok=True)
    rows = []
    for r in csv.DictReader(open(PP / "raw" / "train.csv", encoding="utf-8")):
        labs = [k for k in ("healthy", "rust", "scab") if r[k] == "1"]
        if r["multiple_diseases"] == "1" or len(labs) != 1:
            continue
        dst = small / f"{r['image_id']}.jpg"
        if not dst.exists():
            im = Image.open(PP / "raw" / "images" / f"{r['image_id']}.jpg").convert("RGB")
            s = 256 / min(im.size)
            im.resize((round(im.size[0] * s), round(im.size[1] * s)), Image.BICUBIC).save(dst, quality=95)
        rows.append({"relative_path": str(dst), "class": MAP[labs[0]], "group_id": r["image_id"], "y": ac.CLASSES.index(MAP[labs[0]])})
    out = {"pool": [], "val": [], "test": []}
    for c in ac.CLASSES:
        mine = sorted((r for r in rows if r["class"] == c),
                      key=lambda r: hashlib.sha256(f"{ac.SPLIT_SEED}|pp2020|{r['group_id']}".encode()).hexdigest())
        n = len(mine)
        out["test"] += mine[: round(0.4 * n)]
        out["val"] += mine[round(0.4 * n): round(0.5 * n)]
        out["pool"] += mine[round(0.5 * n):]
    return out


def main() -> int:
    gpu, seed = sys.argv[1], int(sys.argv[2])
    OUT.mkdir(parents=True, exist_ok=True)
    dst = OUT / f"s{seed}.json"
    if dst.exists():
        sys.exit("이미 평가했다.")
    device = torch.device(f"cuda:{gpu}")
    tgt = target_rows()
    src = [r for r in csv.DictReader(open(ROOT / "splits" / "plantvillage_apple_rgb.csv", encoding="utf-8")) if r["split"] == "train"]
    for r in src:
        r["y"] = ac.CLASSES.index(r["class"])
        r["relative_path"] = str(ac.DATA / r["relative_path"])
    pv_test = [r for r in csv.DictReader(open(ROOT / "splits" / "plantvillage_apple_rgb.csv", encoding="utf-8")) if r["split"] == "test"]
    for r in pv_test:
        r["y"] = ac.CLASSES.index(r["class"])
        r["relative_path"] = str(ac.DATA / r["relative_path"])
    pool = tgt["pool"]
    by = {r["group_id"]: r for r in pool}
    hashed = sorted(by, key=lambda g: hashlib.sha256(f"{ac.SPLIT_SEED}|{seed}|{g}".encode()).hexdigest())
    rank = {g: i for i, g in enumerate(hashed)}
    sizes = {g: 1 for g in by}

    def evaluate(net):
        return {"target_val": ac.score(net, tgt["val"], device), "target_test": ac.score(net, tgt["test"], device),
                "source_test": ac.score(net, pv_test, device)}

    t0 = time.time()
    net0 = ac.train_model(src, seed, device)
    base = {"round": 0, "target_labelled": 0, **evaluate(net0)}
    print(seed, "r0", base, flush=True)
    result = {"seed": seed, "config": ac.CFG, "budget_per_round": BUDGET, "rounds": ROUNDS, "source_train_images": len(src),
              "target": {k: len(v) for k, v in tgt.items()},
              "target_class_counts": {k: {c: sum(r["class"] == c for r in v) for c in ac.CLASSES} for k, v in tgt.items()},
              "arms": {}}
    for arm in ARMS:
        chosen, net, hist = [], net0, [base]
        rng = np.random.default_rng(seed)
        for rnd in range(1, ROUNDS + 1):
            done = set(chosen)
            rest = [g for g in hashed if g not in done]
            rr = [by[g] for g in rest]
            if arm == "random":
                new = rest[:BUDGET]
            else:
                P, F = st.embed(net, rr, device)
                if arm == "uncertainty":
                    s = dict(zip(rest, -(P * np.log(P + 1e-12)).sum(1)))
                    new = sorted(rest, key=lambda g: (-s[g], rank[g]))[:BUDGET]
                elif arm == "margin":
                    top = np.sort(P, 1)
                    s = dict(zip(rest, top[:, -1] - top[:, -2]))
                    new = sorted(rest, key=lambda g: (s[g], rank[g]))[:BUDGET]
                elif arm == "coreset":
                    lab = [by[g] for g in chosen]
                    emb = dict(zip(rest, F))
                    if lab:
                        _, FL = st.embed(net, lab, device)
                        emb.update(zip(chosen, FL))
                        new = st.k_center(rest, chosen, emb, sizes, BUDGET)
                    else:
                        _, FS = st.embed(net, src, device)
                        emb.update({f"src{i}": f for i, f in enumerate(FS)})
                        new = st.k_center(rest, [f"src{i}" for i in range(len(FS))], emb, sizes, BUDGET)
                else:
                    onehot = np.eye(P.shape[1])[P.argmax(1)]
                    G = ((P - onehot)[:, :, None] * F[:, None, :]).reshape(len(rr), -1)
                    new = st.kmeanspp(rest, dict(zip(rest, G)), sizes, BUDGET, rng)
            chosen += new
            net = ac.train_model(src + [by[g] for g in chosen], seed, device)
            h = {"round": rnd, "target_labelled": len(chosen),
                 "acquired_class_counts": {c: sum(by[g]["class"] == c for g in new) for c in ac.CLASSES}, **evaluate(net)}
            print(seed, arm, h, flush=True)
            hist.append(h)
        result["arms"][arm] = hist
    full = ac.train_model(src + pool, seed, device)
    result["upper_all_pool"] = {"target_labelled": len(pool), **evaluate(full)}
    tonly = ac.train_model(pool, seed, device)
    result["target_only_all_pool"] = {"target_labelled": len(pool), **evaluate(tonly)}
    result["seconds"] = time.time() - t0
    dst.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
