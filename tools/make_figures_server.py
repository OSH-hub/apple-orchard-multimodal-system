"""논문 그림 가운데 원자료 영상과 서비스 출력이 필요한 것을 만든다. 서버 detection 환경에서 실행한다.

학습·검증 분할의 영상만 쓴다(시험 분할은 읽지 않는다). 예측은 떠 있는 서비스(기본 8765)에 요청해 받는다.
실행: python tools/make_figures_server.py [--base http://127.0.0.1:8765]
출력: ~/apple_p3/figures/*.png (300 dpi)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image, ImageOps

ROOT = Path.home() / "apple_p3"
OUT = ROOT / "figures"
sys.path.insert(0, str(ROOT / "service"))
import replay as R

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "savefig.dpi": 300, "savefig.bbox": "tight",
                     "savefig.pad_inches": 0.03})
CLS4 = {0: ("Flower", "#ffd23f"), 1: ("Shoot", "#ff5d5d"), 2: ("Maybe", "#b388ff"), 3: ("Leaf", "#4cc9f0")}
CLS2 = {"FLOWER": ("Flower", "#ffd23f"), "SYMPTOM": ("Symptom", "#ff5d5d")}


def load(p):
    return ImageOps.exif_transpose(Image.open(p)).convert("RGB")


def gt_boxes(label, w, h):
    out = []
    for line in Path(label).read_text().splitlines():
        c, x, y, bw, bh = line.split()[:5]
        x, y, bw, bh = float(x) * w, float(y) * h, float(bw) * w, float(bh) * h
        out.append((int(c), x - bw / 2, y - bh / 2, bw, bh))
    return out


def show(ax, img, title=None):
    ax.imshow(img)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.4)
    if title:
        ax.set_title(title, pad=2)


def square(ax, img):
    """가운데 정사각형만 보이게 한다. 상자 좌표는 바뀌지 않는다."""
    w, h = img.size
    m = min(w, h)
    ax.set_xlim((w - m) / 2, (w + m) / 2)
    ax.set_ylim((h + m) / 2, (h - m) / 2)


def grid23(height):
    fig = plt.figure(figsize=(7.16, height))
    gs = fig.add_gridspec(2, 3, height_ratios=[0.75, 1.0], wspace=0.03, hspace=0.13)
    return fig, [[fig.add_subplot(gs[r, k]) for k in range(3)] for r in range(2)]


def box(ax, x, y, w, h, color, lw=1.0, ls="-"):
    ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=color, linewidth=lw, linestyle=ls))


def most_boxes(ds, part, n, want=None):
    """정답 상자가 적당히 있는 영상 n장(이름 순으로 고정)."""
    items = []
    for p in sorted((ROOT / "yolo" / ds / "images" / part).iterdir()):
        lab = (ROOT / "yolo" / ds / "labels" / part / (p.stem + ".txt")).read_text().splitlines()
        cls = {int(x.split()[0]) for x in lab}
        if 3 <= len(lab) <= 25 and (want is None or want in cls):
            items.append(p)
    step = max(1, len(items) // n)
    return items[::step][:n]


def fig_detection_data():
    fig, axes = grid23(4.45)
    for ax, p in zip(axes[0], most_boxes("optima", "train", 3)):
        img = load(p)
        show(ax, img)
        for c, x, y, w, h in gt_boxes(ROOT / "yolo" / "optima" / "labels" / "train" / (p.stem + ".txt"), *img.size):
            box(ax, x, y, w, h, "#ff5d5d")
    picks = [most_boxes("erwiam_within", "train", 1, want=k)[0] for k in (0, 1, 3)]
    for ax, p in zip(axes[1], picks):
        img = load(p)
        show(ax, img)
        square(ax, img)
        for c, x, y, w, h in gt_boxes(ROOT / "yolo" / "erwiam_within" / "labels" / "train" / (p.stem + ".txt"), *img.size):
            box(ax, x, y, w, h, CLS4[c][1], lw=1.1)
    axes[0][0].set_title("(a) OPTIMA: apple scab lesions", loc="left", pad=3)
    axes[1][0].set_title("(b) ERWIAM: fire blight symptoms", loc="left", pad=3)
    handles = [plt.Line2D([], [], color=c, lw=2, label=n) for n, c in CLS4.values()]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.02))
    fig.savefig(OUT / "data_detection_samples.png")
    plt.close(fig)


def fig_leaf_grade_data():
    rows = [r for r in csv.DictReader(open(ROOT / "splits" / "plantvillage_apple_rgb.csv", encoding="utf-8")) if r["split"] == "train"]
    names = {"Apple___Apple_scab": "Apple scab", "Apple___Cedar_apple_rust": "Cedar apple rust", "Apple___healthy": "Healthy"}
    crops = {}
    for r in csv.DictReader(open(Path.home() / "apple_smartfarm" / "data" / "crops" / "train_meta.csv", encoding="utf-8")):
        if r["status"] == "ok":
            crops.setdefault(r["grade"], []).append(r)
    fig, axes = plt.subplots(2, 6, figsize=(7.16, 2.85))
    plt.rcParams["axes.titlesize"] = 7
    k = 0
    for cls, name in names.items():
        mine = [r for r in rows if r["class"] == cls]
        for r in (mine[0], mine[len(mine) // 2]):
            show(axes[0][k], load(ROOT / "data" / "plantvillage_apple" / r["relative_path"]), name)
            k += 1
    k = 0
    for g in "ABC":
        mine = crops[g]
        for r in (mine[0], mine[len(mine) // 2]):
            show(axes[1][k], load(r["file"]).resize((256, 256)), f"Grade {g}, {float(r['nir']):.1f} °Bx")
            k += 1
    fig.text(0.125, 0.93, "(a) PlantVillage apple leaves", fontsize=8.5)
    fig.text(0.125, 0.475, "(b) AI Hub Jangsu fruit crops with NIR sugar grade", fontsize=8.5)
    fig.subplots_adjust(wspace=0.04, hspace=0.42, top=0.86)
    plt.rcParams["axes.titlesize"] = 8.5
    fig.savefig(OUT / "data_leaf_grade_samples.png")
    plt.close(fig)


def fig_sensor_data(weather, flower):
    """검증 기간 5일의 기상과 꽃 온도 원자료."""
    t0, t1 = datetime(2019, 5, 24), datetime(2019, 5, 29)
    wt = sorted(t for t in weather if t0 <= t < t1)
    ft = sorted(t for t in flower if t0 <= t < t1)
    fig, axes = plt.subplots(3, 1, figsize=(7.16, 3.6), sharex=True)
    axes[0].plot(ft, [flower[t] for t in ft], color="#d1495b", lw=0.9, label="Flower temperature (thermocouples)")
    axes[0].plot(wt, [weather[t]["Mean_Temperature"] for t in wt], color="#30638e", lw=0.9, label="Air temperature (station)")
    axes[0].set_ylabel("°C"); axes[0].legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0))
    axes[1].plot(wt, [weather[t]["Solar_Radiation"] or 0 for t in wt], color="#edae49", lw=0.9)
    axes[1].set_ylabel("Solar radiation\n(W m$^{-2}$)")
    axes[2].plot(wt, [weather[t]["Relative_Humidity"] for t in wt], color="#00798c", lw=0.9, label="Relative humidity (%)")
    ax2 = axes[2].twinx()
    ax2.plot(wt, [weather[t]["Wind"] for t in wt], color="#7a7a7a", lw=0.7, label="Wind speed")
    axes[2].set_ylabel("RH (%)"); ax2.set_ylabel("Wind (m s$^{-1}$)")
    for ax in axes:
        ax.grid(alpha=0.25, lw=0.4)
    fig.autofmt_xdate(rotation=0, ha="center")
    fig.subplots_adjust(hspace=0.12)
    fig.savefig(OUT / "data_sensor_series.png")
    plt.close(fig)


def fig_detection_output(c):
    """서비스가 낸 탐지 결과(검증 영상). 실선 = 경보 기준 이상 예측, 점선 = 정답."""
    fig, axes = grid23(4.45)
    jobs = [("scab", "optima", "optima", {0: "apple_scab"}, most_boxes("optima", "val", 3)),
            ("fireblight", "erwiam_within", "erwiam_within_merged", {0: "FLOWER", 1: "SYMPTOM"}, most_boxes("erwiam_within", "val", 3))]
    info = {}
    for row, (task, ds, lab_ds, names, picks) in enumerate(jobs):
        for ax, p in zip(axes[row], picks):
            img = load(p)
            r = c.post("/v1/detect", {"request_id": f"fig-{task}-{p.stem}", "source_id": "figure", "sample_id": p.name,
                                      "observed_at": "2021-06-01T10:00:00", "task": task, "image_ref": f"yolo/{ds}/images/val/{p.name}"})[1]
            info[task] = (r["model_version"], r["basis"]["alert_conf"])
            show(ax, img)
            if row == 1:
                square(ax, img)
            for cc, x, y, w, h in gt_boxes(ROOT / "yolo" / lab_ds / "labels" / "val" / (p.stem + ".txt"), *img.size):
                box(ax, x, y, w, h, "white", lw=0.9, ls="--")
            for b in r["boxes"]:
                if b["confidence"] >= r["basis"]["alert_conf"]:
                    x1, y1, x2, y2 = b["xyxy"]
                    col = CLS2.get(b["class"], ("", "#ff5d5d"))[1]
                    box(ax, x1, y1, x2 - x1, y2 - y1, col, lw=1.1)
    axes[0][0].set_title("(a) Apple scab, five-model fusion", loc="left", pad=3)
    axes[1][0].set_title("(b) Fire blight, two-class model", loc="left", pad=3)
    handles = [plt.Line2D([], [], color="#888888", lw=1.2, ls="--", label="Ground truth"),
               plt.Line2D([], [], color="#ff5d5d", lw=2, label="Predicted lesion / symptom"),
               plt.Line2D([], [], color="#ffd23f", lw=2, label="Predicted flower")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.02))
    fig.savefig(OUT / "result_detection_examples.png")
    plt.close(fig)
    return info


def fig_flower_series(c, weather, flower):
    """검증 기간에 서비스가 낸 꽃 온도 추정·예측과 실측."""
    t = datetime(2019, 5, 24, 12, 0)
    obs_t, series = [], {"nowcast": [], "fc1h": [], "fc3h": []}
    while t <= datetime(2019, 5, 30, 20, 0):
        if t in flower:
            for task in series:
                r = c.post("/v1/sensor/forecast", R.sensor_body(weather, flower, t, task, f"fig-{task}-{t.isoformat()}"))[1]
                if r.get("prediction") is not None:
                    series[task].append((datetime.fromisoformat(r["valid_until"]), r["prediction"]))
        t += timedelta(hours=1)
    ft = sorted(x for x in flower if datetime(2019, 5, 24, 12) <= x <= datetime(2019, 5, 30, 23))
    fig, axes = plt.subplots(3, 1, figsize=(7.16, 4.0), sharex=True)
    lab = {"nowcast": "(a) Nowcast", "fc1h": "(b) 1-h forecast", "fc3h": "(c) 3-h forecast"}
    err = {}
    for ax, (task, pts) in zip(axes, series.items()):
        ax.plot(ft, [flower[x] for x in ft], color="#444444", lw=0.8, label="Measured")
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "o", ms=2.2, color="#d1495b", label="System output")
        e = [abs(v - flower[x]) for x, v in pts if x in flower]
        err[task] = (float(np.mean(e)), len(e))
        ax.set_ylabel("°C"); ax.grid(alpha=0.25, lw=0.4)
        ax.text(0.01, 0.9, f"{lab[task]}  (MAE {np.mean(e):.2f} °C, n = {len(e)})", transform=ax.transAxes, va="top", fontsize=8)
    axes[0].legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1, 1.0))
    fig.autofmt_xdate(rotation=0, ha="center")
    fig.subplots_adjust(hspace=0.1)
    fig.savefig(OUT / "result_flower_series.png")
    plt.close(fig)
    return err


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8765")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    c = R.Client(a.base)
    weather, flower = R.load_sensor()
    fig_detection_data()
    fig_leaf_grade_data()
    fig_sensor_data(weather, flower)
    info = {"detection_models": fig_detection_output(c), "flower_series_validation_mae": fig_flower_series(c, weather, flower)}
    (OUT / "server_figures_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps(info, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
