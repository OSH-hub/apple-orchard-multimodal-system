from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import al_classification as ac

ROOT = Path.home() / "apple_p3"
OUT = ROOT / "runs" / "rev1_al_classification"
ARMS = ("uncertainty", "random", "margin", "coreset", "badge")


def embed(net, rows, device):
    net.eval()
    P, F = [None] * len(rows), [None] * len(rows)
    with torch.no_grad(), torch.autocast("cuda"):
        for x, _, i in DataLoader(ac.Leaves(rows, False), batch_size=128, num_workers=8):
            f = net.forward_head(net.forward_features(x.to(device)), pre_logits=True).float()
            p = torch.softmax(net.get_classifier()(f), 1).float()
            for k, j in enumerate(i.numpy()):
                P[j], F[j] = p[k].cpu().numpy(), f[k].cpu().numpy()
    return np.array(P, dtype=np.float64), np.array(F, dtype=np.float64)


def group_mean(rows, vals):
    acc = {}
    for r, v in zip(rows, vals):
        acc.setdefault(r["group_id"], []).append(v)
    return {g: np.mean(v, axis=0) for g, v in acc.items()}


def k_center(cand, labelled, emb, sizes, budget):
    C = np.stack([emb[g] for g in cand])
    L = np.stack([emb[g] for g in labelled])
    d = np.full(len(cand), np.inf)
    for s in range(0, len(L), 512):
        d = np.minimum(d, ((C[:, None, :] - L[None, s:s + 512, :]) ** 2).sum(-1).min(1))
    picked, n = [], 0
    while n < budget:
        j = int(np.argmax(d))
        picked.append(cand[j])
        n += sizes[cand[j]]
        d = np.minimum(d, ((C - C[j]) ** 2).sum(-1))
        d[j] = -1
    return picked


def kmeanspp(cand, emb, sizes, budget, rng):
    C = np.stack([emb[g] for g in cand])
    first = int(np.argmax((C ** 2).sum(1)))
    picked, n = [cand[first]], sizes[cand[first]]
    d = ((C - C[first]) ** 2).sum(1)
    d[first] = 0
    while n < budget:
        j = int(rng.choice(len(cand), p=d / d.sum())) if d.sum() > 0 else int(np.argmax(d))
        picked.append(cand[j])
        n += sizes[cand[j]]
        d = np.minimum(d, ((C - C[j]) ** 2).sum(1))
        d[j] = 0
    return picked


def main() -> int:
    gpu, seed, setting = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    OUT.mkdir(parents=True, exist_ok=True)
    dst = OUT / f"{setting}_s{seed}.json"
    if dst.exists():
        sys.exit("이미 평가했다.")
    device = torch.device(f"cuda:{gpu}")
    init_frac, round_frac = ac.SETTINGS[setting]
    rows = [r for r in csv.DictReader(open(ROOT / "splits" / "plantvillage_apple_rgb.csv", encoding="utf-8"))
            if r["split"] in ("train", "val", "test")]
    for r in rows:
        r["y"] = ac.CLASSES.index(r["class"])
    pool = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    test = [r for r in rows if r["split"] == "test"]
    groups = {}
    for r in pool:
        groups.setdefault(r["group_id"], []).append(r)
    sizes = {g: len(v) for g, v in groups.items()}
    hashed = sorted(groups, key=lambda g: hashlib.sha256(f"{ac.SPLIT_SEED}|{seed}|{g}".encode()).hexdigest())
    rank = {g: i for i, g in enumerate(hashed)}
    l0 = []
    for c in ac.CLASSES:
        mine = [g for g in hashed if groups[g][0]["class"] == c]
        l0 += ac.take(mine, sizes, round(init_frac * sum(sizes[g] for g in mine)))
    l0.sort(key=lambda g: rank[g])
    budget = round(round_frac * len(pool))
    flat = lambda gs: [r for g in gs for r in groups[g]]

    def evaluate(net):
        return {"val": ac.score(net, val, device), "test": ac.score(net, test, device)}

    t0 = time.time()
    net0 = ac.train_model(flat(l0), seed, device)
    base = {"round": 0, "labelled_images": len(flat(l0)), **evaluate(net0)}
    print(setting, seed, "r0", base, flush=True)
    result = {"setting": setting, "seed": seed, "config": ac.CFG, "pool_images": len(pool), "arms": {}}
    for arm in ARMS:
        labelled, net, hist = list(l0), net0, [base]
        rng = np.random.default_rng(seed)
        for rnd in (1, 2):
            done = set(labelled)
            rest = [g for g in hashed if g not in done]
            if arm == "random":
                new = ac.take(rest, sizes, budget)
            else:
                rr = flat(rest)
                P, F = embed(net, rr, device)
                if arm == "uncertainty":
                    s = group_mean(rr, -(P * np.log(P + 1e-12)).sum(1))
                    new = ac.take(sorted(rest, key=lambda g: (-s[g], rank[g])), sizes, budget)
                elif arm == "margin":
                    top = np.sort(P, 1)
                    s = group_mean(rr, top[:, -1] - top[:, -2])
                    new = ac.take(sorted(rest, key=lambda g: (s[g], rank[g])), sizes, budget)
                elif arm == "coreset":
                    lr = flat(labelled)
                    _, FL = embed(net, lr, device)
                    emb = {**group_mean(rr, F), **group_mean(lr, FL)}
                    new = k_center(rest, labelled, emb, sizes, budget)
                else:
                    onehot = np.eye(P.shape[1])[P.argmax(1)]
                    G = ((P - onehot)[:, :, None] * F[:, None, :]).reshape(len(rr), -1)
                    new = kmeanspp(rest, group_mean(rr, G), sizes, budget, rng)
            labelled += new
            net = ac.train_model(flat(labelled), seed, device)
            h = {"round": rnd, "labelled_images": len(flat(labelled)), "acquired_images": len(flat(new)), **evaluate(net)}
            print(setting, seed, arm, h, flush=True)
            hist.append(h)
        result["arms"][arm] = hist
    result["seconds"] = time.time() - t0
    dst.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
