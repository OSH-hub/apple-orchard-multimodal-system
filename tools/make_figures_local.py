from __future__ import annotations

import io
import json
import os
import sys
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image

P = Path(__file__).resolve().parents[1]
OUT = P / "manuscript" / "figures"
FR = os.environ.get("P3_FIG_STYLE") == "frontiers"
SHIFTS = {"data_leaf_grade_samples": 2, "result_detection_examples": 2, "result_flower_series": 2, "result_diameter_scatter": 5,
          "result_al_combined": 1}
SHIFT = 0
PN = lambda s: s[0] + chr(ord(s[1].upper()) + SHIFT) + s[2:] if FR else s


def run(name, f, *a):
    global SHIFT
    SHIFT = SHIFTS.get(name, 0) if FR else 0
    try:
        return f(*a)
    finally:
        SHIFT = 0
if FR:
    OUT = P / "manuscript" / "frontiers" / "figures_src"
sys.path.insert(0, str(P / "training"))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "savefig.dpi": 300, "savefig.bbox": "tight",
                     "savefig.pad_inches": 0.03, "axes.spines.top": False, "axes.spines.right": False})
if FR:
    plt.rcParams["savefig.dpi"] = 400
BLUE, RED, GOLD, TEAL, GREY, PURPLE = "#30638e", "#d1495b", "#edae49", "#00798c", "#8d99ae", "#7b5ea7"
SOFT = {"blue": "#dbe7f3", "red": "#f8dfe2", "gold": "#fbefd5", "teal": "#d5ecee", "grey": "#eceef2", "purple": "#e8e0f3", "white": "#ffffff"}
L = lambda f: json.load(open(P / f, encoding="utf-8"))
W2, W1 = 7.16, 3.5


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(-0.01, 1.01); ax.set_ylim(-0.01, 1.01); ax.axis("off")
    return fig, ax


def node(ax, x, y, w, h, text, fc="grey", ec="#4a4a4a", fs=7.5, bold=False, lw=0.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012", fc=SOFT.get(fc, fc), ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(ax, a, b, color="#4a4a4a", rad=0.0, lw=0.9, ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, lw=lw, color=color, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=1, shrinkB=1))


def save(fig, name):
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print(name)


def workflow():
    fig, ax = canvas(W2, 2.9)
    steps = [("1. Data\npreparation", "six datasets;\nlicences,\nchecksums,\nlabel audit", "blue"),
             ("2. Split\nlock", "splits by capture\nburst, leaf, day,\ntree or orchard", "blue"),
             ("3. Model\ndevelopment", "detection fusion,\nresidual LSTM,\nRGB-D fusion,\nactive learning", "gold"),
             ("4. Locked\ntest", "frozen settings;\nthresholds from\nvalidation;\nevaluated once", "red"),
             ("5. System\nintegration", "one API and\ndashboard; model\nregistry;\nadaptation cycle", "teal"),
             ("6. System\ntests", "ten replay\nscenarios;\nconsistency\ncheck; load test", "teal")]
    w, gap = 0.148, 0.0224
    for i, (t, d, c) in enumerate(steps):
        x = i * (w + gap)
        node(ax, x, 0.60, w, 0.19, t, c, bold=True, fs=7.2)
        node(ax, x, 0.24, w, 0.33, d, "white", fs=6.3)
        if i:
            arrow(ax, (x - gap, 0.695), (x, 0.695))
    ax.text(0.0, 0.93, "Selection uses the validation split only", fontsize=7.2, color=BLUE)
    ax.plot([0, 3 * w + 2 * gap], [0.88, 0.88], color=BLUE, lw=1.6)
    ax.text(3 * (w + gap), 0.93, "No configuration change after this point", fontsize=7.2, color=RED)
    ax.plot([3 * (w + gap), 1], [0.88, 0.88], color=RED, lw=1.6)
    node(ax, 0.0, 0.02, 1.0, 0.13, "Written before execution: evaluation protocol, fusion and active-learning designs, API scenarios and pass criteria",
         "grey", fs=6.6)
    for i in (1, 3, 5):
        arrow(ax, (i * (w + gap) + w / 2, 0.15), (i * (w + gap) + w / 2, 0.24), ls=":")
    save(fig, "workflow")


def architecture():
    fig, ax = canvas(W2, 4.5)
    node(ax, 0.0, 0.86, 0.47, 0.12, "Field inputs\nRGB images, depth, weather records,\nsoil and air sensors", "blue", fs=6.8)
    node(ax, 0.53, 0.86, 0.47, 0.12, "Dashboard\ndetections, forecasts, alerts, input status,\nmodel versions, adaptation history", "blue", fs=6.8)
    ax.add_patch(Rectangle((0.0, 0.33), 1.0, 0.47, fc="#f7f8fa", ec="#4a4a4a", lw=0.8))
    ax.text(0.012, 0.785, "Service layer (HTTP API)", fontsize=7.6, fontweight="bold", va="top")
    ends = [("/v1/detect", "scab, fire blight"), ("/v1/leaf/classify", "leaf disease"), ("/v1/sensor/forecast", "flower temp."),
            ("/v1/fruit/size", "fruit diameter"), ("/v1/fruit/grade", "sugar grade"), ("/v1/al, /v1/models", "adaptation")]
    for i, (a, b) in enumerate(ends):
        node(ax, 0.012 + i * 0.1635, 0.615, 0.153, 0.11, f"{a}\n{b}", "gold" if i < 5 else "teal", fs=6.0)
    node(ax, 0.012, 0.455, 0.48, 0.13, "Request handling\nidempotent request IDs; arrival-time filtering;\nout-of-order flags; fallback models; 24-h alert suppression",
         "white", fs=6.0)
    node(ax, 0.508, 0.455, 0.48, 0.13, "Response\nstatus, model version, valid-until time, expected error,\nmissing inputs, flags, basis of the prediction", "white", fs=6.0)
    node(ax, 0.012, 0.345, 0.976, 0.08, "Store (SQLite): events and responses, alerts, latest state per source, labelling batches", "grey", fs=6.6)
    ax.add_patch(Rectangle((0.0, 0.0), 1.0, 0.27, fc="#f7f8fa", ec="#4a4a4a", lw=0.8))
    ax.text(0.012, 0.255, "Model registry (per version: weights, training data, validation metric, alert threshold, file hash)", fontsize=7.2,
            fontweight="bold", va="top", zorder=5, bbox=dict(fc="#f7f8fa", ec="none", pad=1.5))
    mods = ["YOLOv8 fusion\n(5 models)\nOPTIMA", "YOLOv8m 2-class;\n3-model fusion\nERWIAM", "ResNet-50\nclassifier\nPlantVillage",
            "Ridge + residual\nLSTM\nflower microclimate", "RGB-D ridge\nfusion\nECOPOM", "Image + sensor\nlate fusion\nAI Hub Jangsu"]
    for i, m in enumerate(mods):
        node(ax, 0.012 + i * 0.1635, 0.025, 0.153, 0.16, m, "purple", fs=6.0)
        arrow(ax, (0.012 + i * 0.1635 + 0.0765, 0.185), (0.012 + i * 0.1635 + 0.0765, 0.345), lw=0.7)
    arrow(ax, (0.235, 0.86), (0.235, 0.80)); arrow(ax, (0.765, 0.80), (0.765, 0.86))
    save(fig, "architecture")


def fusion_scheme():
    fig, ax = canvas(W2, 2.4)
    node(ax, 0.0, 0.38, 0.09, 0.24, "Input\nimage", "blue", fs=6.8)
    names = ["YOLOv8m, 1280", "YOLOv8m, 1280,\nstrong augmentation", "YOLOv8x, 1280", "YOLOv8m, 1600", "YOLOv8x, 1280,\nstrong augmentation"]
    for i, n in enumerate(names):
        y = 0.83 - i * 0.195
        node(ax, 0.15, y, 0.20, 0.15, n, "gold", fs=6.0)
        arrow(ax, (0.09, 0.50), (0.15, y + 0.075), lw=0.6)
        arrow(ax, (0.35, y + 0.075), (0.41, 0.50), lw=0.6)
    node(ax, 0.41, 0.28, 0.17, 0.44, "Per class:\nsort boxes by\nconfidence; a box\njoins a cluster if\nIoU ≥ 0.55", "white", fs=6.3)
    node(ax, 0.62, 0.28, 0.17, 0.44, "Cluster box =\nconfidence-\nweighted mean of\nmember boxes", "white", fs=6.3)
    node(ax, 0.83, 0.28, 0.17, 0.44, "Score =\nmean confidence\n× models agreeing\n/ all models", "red", fs=6.3)
    arrow(ax, (0.58, 0.50), (0.62, 0.50)); arrow(ax, (0.79, 0.50), (0.83, 0.50))
    ax.text(0.915, 0.22, "alert if score ≥ threshold\nfixed on validation", ha="center", va="top", fontsize=6.2, color=RED)
    save(fig, "fusion_scheme")


def residual_lstm():
    fig, ax = canvas(W2, 2.3)
    node(ax, 0.0, 0.17, 0.27, 0.66, "24 hourly inputs\nair temperature (max, min, mean),\nhumidity, precipitation, radiation,\nwind speed, wind direction (sin, cos),\ncloud cover, time of day;\nforecast tasks add the flower-\ntemperature history and its mask",
         "blue", fs=6.0)
    node(ax, 0.35, 0.60, 0.19, 0.25, "Ridge regression\non the last 3 h", "gold", fs=6.8)
    node(ax, 0.35, 0.15, 0.19, 0.25, "LSTM (hidden 32)\non all 24 h;\n3 seeds averaged", "purple", fs=6.8)
    node(ax, 0.62, 0.60, 0.15, 0.25, "Linear estimate\n$\\hat{y}_{ridge}$", "white", fs=6.8)
    node(ax, 0.62, 0.15, 0.15, 0.25, "Residual\n$\\hat{r}$", "white", fs=6.8)
    node(ax, 0.85, 0.375, 0.15, 0.25, "Output\n$\\hat{y}_{ridge}+\\hat{r}$", "red", bold=True, fs=6.8)
    for y in (0.725, 0.275):
        arrow(ax, (0.27, 0.5), (0.35, y)); arrow(ax, (0.54, y), (0.62, y)); arrow(ax, (0.77, y), (0.85, 0.5))
    ax.text(0.445, 0.50, "LSTM target: $y-\\hat{y}_{ridge}$", ha="center", va="center", fontsize=6.4, color=PURPLE)
    ax.text(0.5, 0.01, "Tasks: nowcast (0 h), 1-h forecast, 3-h forecast", ha="center", fontsize=6.8)
    save(fig, "residual_lstm")


def adaptation_cycle():
    fig, ax = canvas(W2, 2.9)
    xs = [0.0, 0.26, 0.52, 0.78]
    items = [("1. Serve and score", "uncertainty stored for\nevery processed image\ndetection: mean(1 − conf.)\nclassification: entropy", "blue"),
             ("2. Labelling batch", "POST /v1/al/batches\ntop-n uncertain images\nof the active version;\nearlier batches excluded", "gold"),
             ("3. Retrain, register", "labels added and model\nretrained offline\nPOST /v1/models/reload\n(no service restart)", "purple"),
             ("4. Activate", "POST /v1/models/activate\nresponses carry the new\nversion; earlier history\nis kept", "teal")]
    for x, (t, d, c) in zip(xs, items):
        node(ax, x, 0.66, 0.22, 0.15, t, c, bold=True, fs=7.0)
        node(ax, x, 0.27, 0.22, 0.36, d, "white", fs=6.2)
    for a, b in zip(xs[:-1], xs[1:]):
        arrow(ax, (a + 0.22, 0.735), (b, 0.735))
    arrow(ax, (0.89, 0.27), (0.11, 0.27), rad=-0.13, color=TEAL)
    ax.text(0.5, 0.045, "next round on the remaining images", ha="center", fontsize=6.8, color=TEAL)
    ax.text(0.5, 0.92, "GET /v1/adaptation reports the lineage: round, labelled images, validation metric, batches", ha="center", fontsize=6.8)
    save(fig, "adaptation_cycle")


def state_flow():
    fig, ax = canvas(W2, 3.1)
    f = 6.0
    node(ax, 0.0, 0.76, 0.15, 0.17, "Request\n(request ID, source,\nobserved-at time)", "blue", fs=f)
    node(ax, 0.21, 0.76, 0.16, 0.17, "Same request ID\nseen before?", "white", fs=f)
    node(ax, 0.43, 0.76, 0.17, 0.17, "Keep inputs that\nhad arrived by the\nobservation time", "white", fs=f)
    node(ax, 0.66, 0.76, 0.15, 0.17, "All required\ninputs present?", "white", fs=f)
    node(ax, 0.87, 0.76, 0.13, 0.17, "ok", "teal", bold=True, fs=7)
    node(ax, 0.21, 0.42, 0.16, 0.19, "Return the stored\nresponse; flag:\nduplicate (model\nnot re-run)", "grey", fs=f)
    node(ax, 0.43, 0.42, 0.17, 0.19, "Unreadable image:\nerror (422); the\nservice keeps running", "red", fs=f)
    node(ax, 0.66, 0.42, 0.15, 0.19, "Fallback model\navailable?", "white", fs=f)
    node(ax, 0.87, 0.42, 0.13, 0.19, "degraded\n(missing\ninputs listed)", "gold", bold=True, fs=f)
    node(ax, 0.66, 0.06, 0.15, 0.19, "not_available\n(no value\nreturned)", "red", bold=True, fs=f)
    node(ax, 0.0, 0.03, 0.60, 0.28, "Every response carries the model version, valid-until time,\nexpected error from validation, missing inputs, flags\n(duplicate, out-of-order, late) and the basis of the prediction.\nAlert thresholds are fixed on validation; one alert per source\nand class within 24 h.",
         "grey", fs=f)
    arrow(ax, (0.15, 0.845), (0.21, 0.845)); arrow(ax, (0.37, 0.845), (0.43, 0.845)); arrow(ax, (0.60, 0.845), (0.66, 0.845)); arrow(ax, (0.81, 0.845), (0.87, 0.845))
    arrow(ax, (0.29, 0.76), (0.29, 0.61)); arrow(ax, (0.735, 0.76), (0.735, 0.61)); arrow(ax, (0.81, 0.515), (0.87, 0.515)); arrow(ax, (0.735, 0.42), (0.735, 0.25))
    arrow(ax, (0.515, 0.76), (0.515, 0.61), ls=":")
    for x, y, t in ((0.385, 0.875, "no"), (0.30, 0.67, "yes"), (0.825, 0.875, "yes"), (0.745, 0.67, "no"), (0.825, 0.545, "yes"), (0.745, 0.32, "no")):
        ax.text(x, y, t, fontsize=6.0, color="#4a4a4a")
    save(fig, "state_flow")


def rgbd_geometry():
    from matplotlib.patches import Ellipse
    fig, ax = canvas(W1, 2.2)
    ax.plot([0.05, 0.74], [0.47, 0.80], color=GREY, lw=0.8); ax.plot([0.05, 0.74], [0.47, 0.14], color=GREY, lw=0.8)
    ax.plot([0.05], [0.47], "o", color="#4a4a4a", ms=5)
    ax.text(0.02, 0.36, "camera", fontsize=7)
    ax.plot([0.30, 0.30], [0.35, 0.59], color=BLUE, lw=2.2); ax.text(0.20, 0.64, "box side $s$ (px)", fontsize=7, color=BLUE)
    ax.add_patch(Ellipse((0.74, 0.47), 0.66 * 2.2 / 3.5, 0.66, fc=SOFT["red"], ec=RED, lw=1.0))
    ax.annotate("", (0.74, 0.80), (0.74, 0.14), arrowprops=dict(arrowstyle="<->", color=RED, lw=0.9))
    ax.text(0.76, 0.46, "$D$ (mm)", fontsize=7.5, color=RED)
    ax.annotate("", (0.74, 0.05), (0.05, 0.05), arrowprops=dict(arrowstyle="<->", color=TEAL, lw=0.9))
    ax.text(0.40, 0.075, "depth $z$ (m)", fontsize=7, color=TEAL, ha="center")
    ax.text(0.5, 0.93, "$D \\propto s \\cdot z$;  ridge on [$w$, $h$, $z$, $wz$, $hz$, $sz$]", ha="center", fontsize=7.4)
    save(fig, "rgbd_geometry")


def ecopom_sample():
    z = zipfile.ZipFile(r"RAW_DATA_ROOT\additional_growth\ecopom_growth_10687504\OpenAcces_RGBD_apple_dataset-v1.1.0.zip")
    base = "ECOPOM-OpenAcces_RGBD_apple_dataset-5c61135/dataset/1_0m/HIGH/2022_08_05/P1"
    if base + ".png" not in z.namelist():
        base = sorted(n[:-4] for n in z.namelist() if "/1_0m/HIGH/" in n and n.endswith("P1.png"))[8]
    img = Image.open(io.BytesIO(z.read(base + ".png"))).convert("RGB")
    depth = np.load(io.BytesIO(z.read(base + ".npy"))).astype(float)
    objs = json.loads(z.read(base + ".json"))["objects"]
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.55))
    axes[0].imshow(img); axes[0].set_title(PN("(a) RGB image with manual fruit boxes"), loc="left")
    d = np.where(depth > 0, depth, np.nan)
    im = axes[1].imshow(d, cmap="viridis_r", vmin=np.nanpercentile(d, 2), vmax=min(np.nanpercentile(d, 98), 3.0))
    axes[1].set_title(PN("(b) Depth map (m)"), loc="left")
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True); s.set_linewidth(0.4)
        for o in objs:
            (x1, y1), (x2, y2) = o["points"]["exterior"]
            ax.add_patch(Rectangle((min(x1, x2), min(y1, y2)), abs(x2 - x1), abs(y2 - y1), fill=False, ec="#ff5d5d" if ax is axes[0] else "white", lw=0.9))
    fig.colorbar(im, ax=axes[1], fraction=0.035, pad=0.02)
    fig.subplots_adjust(wspace=0.04)
    save(fig, "data_ecopom_rgbd")
    return base.split("/dataset/")[1]


def splits():
    rows = [("OPTIMA (scab detection)", "capture burst", [345, 77, 82], "images"),
            ("ERWIAM (fire blight detection)", "capture burst", [1356, 138, 204], "images"),
            ("ERWIAM, visit-held-out", "visit", [346, 61, 1291], "images"),
            ("PlantVillage apple (leaf disease)", "leaf ID", [1782, 386, 382], "images"),
            ("Flower microclimate (temperature)", "observation day", [9, 8, 8], "days")]
    fs = 8 if FR else 6.8
    fig, ax = plt.subplots(figsize=((4.3, 2.5) if FR else (W2, 2.3)))
    for i, (name, unit, n, what) in enumerate(rows[::-1]):
        tot, left = sum(n), 0
        for v, c, lab in zip(n, (BLUE, GOLD, RED), ("Train", "Validation", "Test")):
            ax.barh(i, v / tot, left=left, color=c, height=0.62, label=lab if i == 0 else None)
            ax.text(left + v / tot / 2, i, f"{v:,}", ha="center", va="center", fontsize=fs, color="white" if c != GOLD else "black")
            left += v / tot
        ax.text(1.01, i, f"{what}; split by {unit}", va="center", fontsize=fs)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows[::-1]])
    ax.set_xlim(0, 1); ax.set_xlabel("Share of samples")
    ax.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    note = ("ECOPOM (924 boxes, 24 fruits): tree-held-out 2-fold and forward-in-time.", "AI Hub Jangsu (21,443 fruits, 15 orchards): orchard-held-out 5-fold.")
    fig.text(0.5, -0.22 if FR else -0.15, chr(10).join(note) if FR else "   ".join(note), fontsize=fs if FR else 6.6, ha="center")
    save(fig, "data_splits")


def detection_bars(S):
    d = S["detection"]
    rows = [("ERWIAM\n4-class", d["erwiam_within"], "ensemble_all_three", "single_baseline"),
            ("ERWIAM 4-class\nvisit-held-out", d["erwiam_primary"], "ensemble_all_four", "single_baseline"),
            ("OPTIMA\n1-class", d["optima"], "ensemble_all_five", "single_augx")]
    fig, ax = plt.subplots(figsize=(W1, 2.6))
    two = d["erwiam_within"]["two_class"]["test_map50"]
    ax.bar(0, two["mean"], 0.36, color=TEAL, label="Two-class model")
    ax.plot([0] * 3, two["by_seed"], "o", ms=2.5, color="black")
    for i, (name, v, e, s) in enumerate(rows, start=1):
        for off, key, col, lab in ((-0.19, s, GREY, "Single model"), (0.19, e, RED, "Model fusion")):
            ax.bar(i + off, v[key]["test_map50"]["mean"], 0.36, color=col, label=lab if i == 1 else None)
            ax.plot([i + off] * 3, v[key]["test_map50"]["by_seed"], "o", ms=2.5, color="black")
        ax.text(i, max(v[e]["test_map50"]["by_seed"]) + 0.03, f"+{v['ensemble_minus_single']['difference']['mean']:.3f}", ha="center", fontsize=7, color=RED)
    ax.set_xticks(range(4)); ax.set_xticklabels(["ERWIAM\n2-class"] + [r[0] for r in rows], fontsize=6.6)
    ax.set_ylabel("Test mAP@0.5"); ax.set_ylim(0, 0.85)
    ax.legend(frameon=False, fontsize=6.8, loc="upper right")
    save(fig, "result_detection_bars")


def class_ap(S):
    d = S["detection"]["erwiam_within"]
    four = d["ensemble_all_three"]["test_by_class"]; two = d["two_class"]["test_by_class"]
    labels = ["Flower", "Shoot", "Maybe", "Leaf", "Flower", "Symptom"]
    keys = [("FLOWER", four), ("SHOOT_", four), ("MAYBE_", four), ("LEAF__", four), ("FLOWER", two), ("SYMPTOM", two)]
    fig, ax = plt.subplots(figsize=(W1, 2.3))
    for i, (k, src) in enumerate(keys):
        v = [s[k] for s in src]
        ax.bar(i + (0.4 if i > 3 else 0), np.mean(v), 0.62, color=RED if i < 4 else TEAL)
        ax.plot([i + (0.4 if i > 3 else 0)] * 3, v, "o", ms=2.5, color="black")
        ax.text(i + (0.4 if i > 3 else 0), max(v) + 0.02, f"{np.mean(v):.2f}", ha="center", fontsize=6.8)
    ax.set_xticks([0, 1, 2, 3, 4.4, 5.4]); ax.set_xticklabels(labels, fontsize=7)
    ax.text(1.5, 0.93, "four-class fusion", ha="center", fontsize=7, color=RED); ax.text(4.9, 0.93, "two-class model", ha="center", fontsize=7, color=TEAL)
    ax.set_ylabel("Test AP@0.5"); ax.set_ylim(0, 1.0)
    save(fig, "result_class_ap")


def flower_bars(S):
    f = S["flower_temperature"]
    models = [("simple_test", "Naive baseline", GREY), ("ridge_test", "Ridge", GOLD), ("lstm_test", "LSTM alone", BLUE),
              ("lstm_resid+h32_test", "Ridge + residual LSTM", RED)]
    fig, ax = plt.subplots(figsize=(W1, 2.4))
    for i, task in enumerate(("nowcast", "fc1h", "fc3h")):
        for j, (k, lab, col) in enumerate(models):
            m, ci = f[task][k]["mae"], f[task][k]["ci95_day"]
            ax.bar(i + (j - 1.5) * 0.2, m, 0.19, color=col, label=lab if i == 0 else None,
                   yerr=[[m - ci[0]], [ci[1] - m]], error_kw=dict(lw=0.6, capsize=1.5))
    ax.set_xticks(range(3)); ax.set_xticklabels(["Nowcast", "1-h forecast", "3-h forecast"])
    ax.set_ylabel("Test MAE (°C)"); ax.legend(frameon=False, fontsize=6.6, loc="upper left")
    save(fig, "result_flower_bars")


def diameter(E):
    import ecopom_fusion as F
    names = [("rgb", "RGB only", GREY), ("depth", "Depth only", BLUE), ("rgb_dist", "RGB + distance group", GOLD),
             ("geo_fusion", "Geometric fusion", TEAL), ("learned_fusion", "RGB-D fusion", RED)]
    fig, ax = plt.subplots(figsize=(W1, 2.4))
    for i, pr in enumerate(("tree_excluded_2fold", "temporal_forward")):
        for j, (k, lab, col) in enumerate(names):
            v = E["protocols"][pr]["models"][k]
            m, ci = v["diameter_mae_mm"], v["diameter_mae_ci95"]
            ax.bar(i + (j - 2) * 0.16, m, 0.15, color=col, label=lab if i == 0 else None, yerr=[[m - ci[0]], [ci[1] - m]],
                   error_kw=dict(lw=0.6, capsize=1.5))
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Tree-held-out", "Forward-in-time"])
    ax.set_ylabel("Diameter MAE (mm)"); ax.legend(frameon=False, fontsize=6.6)
    save(fig, "result_diameter_bars")

    rows = [r for r in F.features() if r["z"] is not None]
    y, pred = [], {"rgb_dist": [], "learned_fusion": []}
    for t in ("P1", "P2"):
        tr, te = [r for r in rows if r["tree"] != t], [r for r in rows if r["tree"] == t]
        p = F.predict(tr, te)
        y += [r["diameter_mm"] for r in te]
        for k in pred:
            pred[k] += list(p[k])
    y = np.array(y)
    check = {k: float(np.mean(np.abs(np.array(v) - y))) for k, v in pred.items()}
    for k in pred:
        assert abs(check[k] - E["protocols"]["tree_excluded_2fold"]["models"][k]["diameter_mae_mm"]) < 1e-6, (k, check[k])
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.3 if FR else 3.0), sharex=True, sharey=True)
    lo, hi = y.min() - 4, y.max() + 4
    for ax, (k, lab, col) in zip(axes, (("rgb_dist", PN("(a) RGB + distance group"), GOLD), ("learned_fusion", PN("(b) RGB-D fusion"), RED))):
        ax.plot([lo, hi], [lo, hi], color="#4a4a4a", lw=0.7)
        ax.scatter(y, pred[k], s=5, color=col, alpha=0.55, linewidths=0)
        ax.set_title(f"{lab}: MAE {check[k]:.2f} mm", loc="left"); ax.set_xlabel("Caliper diameter (mm)")
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal"); ax.grid(alpha=0.25, lw=0.4)
    axes[0].set_ylabel("Estimated diameter (mm)")
    save(fig, "result_diameter_scatter")


def al_classification():
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.6), sharey=True)
    for ax, (setting, title) in zip(axes, (("main", PN("(a) Main budget")), ("low", PN("(b) Low budget")))):
        J = [L(f"results/locked_test_20261125/al_classification/{setting}_s{s}.json") for s in range(10)]
        x = [h["labelled_images"] for h in J[0]["arms"]["uncertainty"]]
        for arm, col, lab in (("random", GREY, "Random selection"), ("uncertainty", RED, "Uncertainty selection")):
            Y = np.array([[h["test"]["macro_f1"] for h in j["arms"][arm]] for j in J])
            for row in Y:
                ax.plot(x, row, color=col, lw=0.5, alpha=0.35)
            ax.plot(x, Y.mean(0), "o-", color=col, lw=1.6, ms=3.5, label=lab)
            ax.text(x[-1] + (x[-1] - x[0]) * 0.02, Y.mean(0)[-1], f"{Y.mean(0)[-1]:.3f}", fontsize=7, color=col, va="center")
        ax.set_title(title, loc="left"); ax.set_xlabel("Labelled images"); ax.set_xticks(x); ax.grid(alpha=0.25, lw=0.4)
        ax.set_xlim(x[0] - (x[-1] - x[0]) * 0.05, x[-1] + (x[-1] - x[0]) * 0.17)
    axes[0].set_ylabel("Test macro-F1"); axes[0].legend(frameon=False, loc="lower right")
    save(fig, "result_al_classification")


def al_combined(S):
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.5))
    for ax, (setting, title) in zip(axes, (("main", PN("(a) Leaf classification, main budget")), ("low", PN("(b) Leaf classification, low budget")))):
        J = [L(f"results/locked_test_20261125/al_classification/{setting}_s{s}.json") for s in range(10)]
        x = [h["labelled_images"] for h in J[0]["arms"]["uncertainty"]]
        for arm, col, lab in (("random", GREY, "Random selection"), ("uncertainty", RED, "Uncertainty selection")):
            Y = np.array([[h["test"]["macro_f1"] for h in j["arms"][arm]] for j in J])
            for row in Y:
                ax.plot(x, row, color=col, lw=0.5, alpha=0.35)
            ax.plot(x, Y.mean(0), "o-", color=col, lw=1.6, ms=3.5, label=lab)
            ax.text(x[-1] + (x[-1] - x[0]) * 0.03, Y.mean(0)[-1], f"{Y.mean(0)[-1]:.3f}", fontsize=7, color=col, va="center")
        ax.set_title(title, loc="left"); ax.set_xlabel("Labelled images"); ax.set_xticks(x); ax.grid(alpha=0.25, lw=0.4)
        ax.set_xlim(x[0] - (x[-1] - x[0]) * 0.05, x[-1] + (x[-1] - x[0]) * 0.27); ax.set_ylim(0.55, 1.005)
    axes[0].set_ylabel("Test macro-F1"); axes[0].legend(frameon=False, loc="lower right", fontsize=7)
    m = S["al_detection"]["models"]
    x, ax = [271, 474, 677], axes[2]
    for arm, col in (("random", GREY), ("uncertainty", RED)):
        Y = np.array([m["r0"]["test_map50"]["by_seed"], m[f"{arm}_r1"]["test_map50"]["by_seed"], m[f"{arm}_r2"]["test_map50"]["by_seed"]]).T
        for row in Y:
            ax.plot(x, row, color=col, lw=0.5, alpha=0.5)
        ax.plot(x, Y.mean(0), "o-", color=col, lw=1.6, ms=3.5)
    ax.set_title(PN("(c) Fire blight detection"), loc="left")
    ax.set_xticks(x); ax.set_xlabel("Labelled images"); ax.set_ylabel("Test mAP@0.5"); ax.grid(alpha=0.25, lw=0.4)
    fig.tight_layout()
    save(fig, "result_al_combined")


def al_detection(S):
    m = S["al_detection"]["models"]
    x = [271, 474, 677]
    fig, ax = plt.subplots(figsize=(W1, 2.4))
    for arm, col, lab in (("random", GREY, "Random selection"), ("uncertainty", RED, "Uncertainty selection")):
        Y = np.array([m["r0"]["test_map50"]["by_seed"], m[f"{arm}_r1"]["test_map50"]["by_seed"], m[f"{arm}_r2"]["test_map50"]["by_seed"]]).T
        for row in Y:
            ax.plot(x, row, color=col, lw=0.5, alpha=0.5)
        ax.plot(x, Y.mean(0), "o-", color=col, lw=1.6, ms=3.5, label=lab)
    ax.set_xticks(x); ax.set_xlabel("Labelled images"); ax.set_ylabel("Test mAP@0.5"); ax.grid(alpha=0.25, lw=0.4)
    ax.legend(frameon=False, loc="lower right")
    save(fig, "result_al_detection")


def adaptation_replay(Rp):
    s = Rp["scenarios"]["S9"]
    fig, ax = canvas(W2, 2.0)
    xs = [0.02, 0.38, 0.74]
    for x, v in zip(xs, s["lineage"]):
        node(ax, x, 0.55, 0.24, 0.3, f"{v['version'].replace('detect_fireblight_', '')}\n{v['labelled_images']} labelled images\nvalidation mAP@0.5 {v['val_map50']:.3f}",
             "purple", fs=7.2)
    for x, r in zip(xs, s["rounds"]):
        arrow(ax, (x + 0.24, 0.70), (x + 0.36, 0.70))
        node(ax, x + 0.135, 0.04, 0.33, 0.40, f"Round {r['round']}: {r['sent']:,} images served\nby {r['batch_model'].replace('detect_fireblight_', '')}; batch of {r['batch_size']}\n"
             f"({r['without_detection_in_batch']} without detections)\n"
             f"same as the experiment's selection:\n{round(r['overlap_with_experiment_selection'] * r['batch_size'])} of {r['batch_size']}", "white", fs=6.4)
        arrow(ax, (x + 0.30, 0.42), (x + 0.30, 0.68), ls=":")
    save(fig, "result_adaptation_replay")


def load(T):
    names = [("detect_scab_ensemble", "Scab, 5-model fusion", RED), ("detect_fireblight_2class", "Fire blight, 2-class", GOLD),
             ("detect_scab_single", "Scab, single model", GREY), ("grade", "Sugar grade", PURPLE), ("leaf", "Leaf disease", TEAL),
             ("size", "Fruit diameter", BLUE), ("sensor", "Flower temperature", "#4a4a4a")]
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.7))
    for k, lab, col in names:
        e = T["endpoints"][k]
        axes[0].plot([1, 4, 16], [e[f"concurrency_{c}"]["latency_ms_p50"] for c in (1, 4, 16)], "o-", color=col, lw=1.2, ms=3, label=lab)
        axes[1].plot([1, 4, 16], [e[f"concurrency_{c}"]["throughput_req_per_s"] for c in (1, 4, 16)], "o-", color=col, lw=1.2, ms=3)
    for ax, yl, t in zip(axes, ("Median latency (ms)", "Throughput (requests/s)"), (PN("(a) Latency"), PN("(b) Throughput"))):
        ax.set_xscale("log", base=2); ax.set_xticks([1, 4, 16]); ax.set_xticklabels(["1", "4", "16"]); ax.set_xlabel("Concurrent requests")
        ax.set_ylabel(yl); ax.set_title(t, loc="left"); ax.grid(alpha=0.25, lw=0.4)
    axes[0].set_yscale("log")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=6.6, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.22))
    save(fig, "result_load")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    S = L("results/locked_test_20261125/locked_test_summary.json")
    workflow(); architecture(); fusion_scheme(); residual_lstm(); adaptation_cycle(); state_flow(); rgbd_geometry()
    print("ecopom sample:", ecopom_sample())
    splits(); detection_bars(S); class_ap(S); flower_bars(S)
    run("result_diameter_scatter", diameter, L("results/fusion_20261123/ecopom_summary.json"))
    al_classification(); al_detection(S)
    if FR:
        run("result_al_combined", al_combined, S)
    adaptation_replay(L("results/service_20261125/replay_1.json")); load(L("results/service_20261125/loadtest.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
