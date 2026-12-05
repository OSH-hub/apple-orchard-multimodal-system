import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ecopom_fusion as ef

def boot(rows, preds, pairs):
    y = np.array([r["diameter_mm"] for r in rows])
    fruit = [(r["tree"], r["fruit"]) for r in rows]
    fruits = sorted(set(fruit))
    fidx = {f: [i for i, x in enumerate(fruit) if x == f] for f in fruits}
    rng = np.random.default_rng(0)
    draws = [rng.integers(0, len(fruits), len(fruits)) for _ in range(ef.BOOT)]
    out = {}
    for a, b in pairs:
        ea, eb = np.abs(preds[a] - y), np.abs(preds[b] - y)
        d = np.array([np.concatenate([ea[fidx[fruits[j]]] for j in dr]).mean() - np.concatenate([eb[fidx[fruits[j]]] for j in dr]).mean() for dr in draws])
        per_fruit = [ea[fidx[f]].mean() < eb[fidx[f]].mean() for f in fruits]
        out[f"{a}-{b}"] = {"mae_diff_mm": float(ea.mean() - eb.mean()), "ci95": np.percentile(d, [2.5, 97.5]).tolist(),
                           "fruits_a_better": int(sum(per_fruit)), "fruits": len(fruits)}
    return out

rows = [r for r in ef.features() if r["z"] is not None]
pairs = [("learned_fusion", "geo_fusion"), ("learned_fusion", "rgb_dist"), ("geo_fusion", "rgb_dist")]
rep = {}
te, pr = [], {m: [] for m in ef.MODELS}
for t in ("P1", "P2"):
    tr, tt = [r for r in rows if r["tree"] != t], [r for r in rows if r["tree"] == t]
    p = ef.predict(tr, tt); te += tt
    for m in ef.MODELS: pr[m].append(p[m])
rep["tree_excluded_2fold"] = boot(te, {m: np.concatenate(v) for m, v in pr.items()}, pairs)
tr = [r for r in rows if r["split_temporal"] == "train"]; tt = [r for r in rows if r["split_temporal"] == "test"]
rep["temporal_forward"] = boot(tt, ef.predict(tr, tt), pairs)
out = ef.PROJECT / "results" / "rev1_20261203" / "ecopom_paired.json"
out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
print(json.dumps(rep, indent=1))
