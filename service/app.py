"""P3 통합 API 서버. 설계는 docs/API_화면_설계.md.

파이썬 표준 라이브러리의 HTTP 서버와 SQLite만 쓴다(서버에 패키지를 설치하지 않는다).
추론은 torch·ultralytics(서버 detection 환경)를 쓴다.

실행: python service/app.py --port 8765 --db ~/apple_p3/service_data/run.sqlite --device 0
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

ROOT = Path.home() / "apple_p3"
MODELS = ROOT / "service_models"
STATIC = Path(__file__).resolve().parent / "static"
ALLOWED_IMAGE_ROOTS = [ROOT / "yolo", ROOT / "data"]
SUPPRESS_HOURS = 24
LIST_CONF = 0.1  # 응답에 싣는 상자의 최소 신뢰도(불확실성 정의와 같다)
DETECT_TASKS = ("scab", "fireblight")
TASKS = ("scab", "fireblight", "leaf", "grade", "sensor", "size")


def iou_matrix(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


def fuse(boxes, scores, n_models, thr):
    """상자 가중 평균. training/eval_ensemble.py 의 fuse 와 같은 식이다(시험에서 평가한 묶음 방법)."""
    fused, members = [], []
    for i in np.argsort(-scores):
        b, s = boxes[i], scores[i]
        k = -1
        if fused:
            iou = iou_matrix(b[None], np.array(fused))[0]
            if iou.max() >= thr:
                k = int(iou.argmax())
        if k < 0:
            fused.append(b.copy()); members.append([(b, s)])
        else:
            members[k].append((b, s))
            w = np.array([m[1] for m in members[k]])
            fused[k] = (np.array([m[0] for m in members[k]]) * w[:, None]).sum(0) / w.sum()
    out_s = [np.mean([m[1] for m in ms]) * min(len(ms), n_models) / n_models for ms in members]
    return np.array(fused).reshape(-1, 4), np.array(out_s)


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


class ApiError(Exception):
    def __init__(self, http, code, message):
        super().__init__(message)
        self.http, self.code, self.message = http, code, message


def parse_time(value, name):
    if not isinstance(value, str):
        raise ApiError(400, "bad_time", f"{name} 는 ISO 8601 문자열이어야 한다")
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        raise ApiError(400, "bad_time", f"{name} 를 시각으로 읽을 수 없다: {value}")


# --------------------------------------------------------------------------- 모델
class Registry:
    """service_models 폴더의 모델을 읽고 과제별 활성 버전을 관리한다."""

    def __init__(self, device):
        self.device = device
        self.lock = threading.Lock()  # GPU 추론은 한 번에 하나씩
        self.meta, self.loaded, self.active, self.selftest = {}, {}, {}, {}
        self.reload()

    def reload(self):
        """service_models 폴더를 다시 읽는다. 새 버전을 목록에 더할 뿐이고 사용 중인 버전은 바꾸지 않는다."""
        added = []
        for p in sorted(MODELS.glob("*/meta.json")):
            m = json.loads(p.read_text(encoding="utf-8"))
            m["dir"] = str(p.parent)
            m.setdefault("task", m["version"].split("_")[0])  # sensor_v1, size_v1
            if m["version"] not in self.meta:
                added.append(m["version"])
            self.meta[m["version"]] = m
        for task in TASKS:
            vs = self.versions(task)
            if task not in self.active and vs:
                # 기본 활성 버전: 내보낼 때 기본으로 표시한 것, 없으면 검증 mAP가 가장 높은 것
                flagged = [v for v in vs if self.meta[v].get("default")]
                self.active[task] = flagged[0] if flagged else max(vs, key=lambda v: self.meta[v].get("val", {}).get("map50", 0))
        return added

    def versions(self, task):
        return sorted(v for v, m in self.meta.items() if m["task"] == task)

    def detector(self, version, file="weights.pt"):
        if (version, file) not in self.loaded:
            from ultralytics import RTDETR, YOLO
            # 모델 계열은 meta.json 의 family 로 구분한다(없으면 YOLO). 계열이 달라도 같은 경로·같은 응답 형식으로 서비스한다.
            cls = RTDETR if self.meta[version].get("family") == "rtdetr" else YOLO
            self.loaded[version, file] = cls(str(Path(self.meta[version]["dir"]) / file))
        return self.loaded[version, file]

    def detect_boxes(self, version, img):
        """(상자 xyxy, 신뢰도, 클래스 번호). 묶음 버전은 구성 모델의 예측을 클래스별로 합친다."""
        m = self.meta[version]
        raw = lambda r: (r.boxes.xyxy.cpu().numpy().astype(float), r.boxes.conf.cpu().numpy().astype(float),
                         r.boxes.cls.cpu().numpy().astype(int))
        if m.get("kind") != "ensemble":
            return raw(self.detector(version).predict(img, imgsz=m["imgsz"], conf=LIST_CONF, device=self.device, verbose=False)[0])
        per = [raw(self.detector(version, x["file"]).predict(img, imgsz=x["imgsz"], conf=m["member_conf"], device=self.device,
                                                              verbose=False)[0]) for x in m["members"]]
        pb, ps, pc = [np.zeros((0, 4))], [np.zeros(0)], [np.zeros(0, int)]
        for c in sorted(int(k) for k in m["names"]):
            b = np.concatenate([x[0][x[2] == c] for x in per])
            s = np.concatenate([x[1][x[2] == c] for x in per])
            if len(s):
                fb, fs = fuse(b, s, len(per), m["fusion_iou"])
                pb.append(fb); ps.append(fs); pc.append(np.full(len(fs), c))
        pb, ps, pc = np.concatenate(pb), np.concatenate(ps), np.concatenate(pc)
        keep = np.argsort(-ps)[: int((ps >= LIST_CONF).sum())]
        return pb[keep], ps[keep], pc[keep]

    def leaf(self, version):
        if version not in self.loaded:
            import timm
            import torch
            m = self.meta[version]
            net = timm.create_model(m["arch"], pretrained=False, num_classes=len(m["classes"]))
            net.load_state_dict(torch.load(Path(m["dir"]) / "weights.pt", map_location="cpu"))
            self.loaded[version] = net.eval().to(self.torch_device())
        return self.loaded[version]

    def grade(self, version):
        if version not in self.loaded:
            import timm
            import torch
            m = self.meta[version]
            net = timm.create_model(m["backbone"]["arch"], pretrained=False, num_classes=0)
            net.load_state_dict(torch.load(Path(m["dir"]) / m["backbone"]["file"], map_location="cpu"))
            cfg = {k: (tuple(v) if isinstance(v, list) else v) for k, v in m["backbone"]["data_config"].items()}
            self.loaded[version] = {"net": net.eval().to(self.torch_device()), "tf": timm.data.create_transform(**cfg),
                                    "w": dict(np.load(Path(m["dir"]) / "model.npz"))}
        return self.loaded[version]

    def torch_device(self):
        import torch
        return torch.device("cpu" if self.device == "cpu" else f"cuda:{self.device}")

    def sensor(self, version):
        if version not in self.loaded:
            import torch
            from torch import nn
            m = self.meta[version]
            d = Path(m["dir"])

            class Net(nn.Module):
                def __init__(self, dim, hidden):
                    super().__init__()
                    self.lstm = nn.LSTM(dim, hidden, 1, batch_first=True)
                    self.drop = nn.Dropout(0.0)
                    self.head = nn.Linear(hidden, 1)

                def forward(self, x):
                    out, _ = self.lstm(x)
                    return self.head(self.drop(out[:, -1])).squeeze(-1)

            tasks = {}
            for task, t in m["tasks"].items():
                nets = []
                for s in m["seeds"]:
                    net = Net(t["input_dim"], m["hidden"])
                    net.load_state_dict(torch.load(d / f"{task}_lstm_s{s}.pt", map_location="cpu"))
                    nets.append(net.eval())
                r = np.load(d / f"{task}_ridge.npz")
                tasks[task] = {"nets": nets, "coef": r["coef"], "intercept": float(r["intercept"])}
            self.loaded[version] = tasks
        return self.loaded[version]


def sensor_predict(reg, version, task, observed_at, weather, flower):
    """기상 24시간(+꽃 온도 이력)으로 꽃 온도를 추정·예측한다. 학습 때와 같은 방식으로 입력을 만든다."""
    import torch
    m = reg.meta[version]
    t = m["tasks"].get(task)
    if t is None:
        raise ApiError(400, "bad_task", f"task 는 {sorted(m['tasks'])} 중 하나여야 한다")
    H = m["window_hours"]
    floor = observed_at.replace(minute=0, second=0, microsecond=0)
    grid = [floor - timedelta(hours=k) for k in range(H - 1, -1, -1)]
    missing, null_fields, rows = [], [], []
    for g in grid:
        w = weather.get(g)
        if w is None:
            missing.append(f"weather@{g.isoformat()}")
            continue
        vals = []
        for c in m["weather_fields"]:
            v = w.get(c)
            if v is None:
                null_fields.append(f"{c}@{g.isoformat()}")
                v = float("nan")
            vals.append(float(v))
        wd = w.get("WindDir")
        rad = math.radians(float(wd)) if wd is not None else float("nan")
        hour = g.hour + g.minute / 60
        vals += [math.sin(rad), math.cos(rad), math.sin(2 * math.pi * hour / 24), math.cos(2 * math.pi * hour / 24)]
        vals += [1.0 if str(w.get("Cloud_Cover")) == c else 0.0 for c in m["cloud_categories"]]
        rows.append(vals)
    if missing:
        return None, {"missing": missing, "null_fields": null_fields}
    x = (np.array(rows, dtype=np.float32) - np.array(m["w_mean"], dtype=np.float32)) / np.array(m["w_std"], dtype=np.float32)
    x = np.nan_to_num(x)
    frac = np.float32((observed_at - floor).total_seconds() / 3600)
    parts = [x, np.full((H, 1), frac, dtype=np.float32)]
    used_history = 0
    if t["uses_flower_history"]:
        hist = [flower.get(observed_at - timedelta(hours=k)) for k in range(H - 1, -1, -1)]
        mask = np.array([h is not None for h in hist], dtype=np.float32)
        hv = np.array([h if h is not None else 0.0 for h in hist], dtype=np.float32)
        parts += [(((hv - m["y_mean"]) / m["y_std"]) * mask)[:, None], mask[:, None]]
        used_history = int(mask.sum())
    x = np.concatenate(parts, axis=1).astype(np.float32)
    mdl = reg.sensor(version)[task]
    ridge = float(x[-3:].reshape(-1).astype(np.float64) @ mdl["coef"] + mdl["intercept"])
    with torch.no_grad():
        z = [float(net(torch.tensor(x[None]))[0]) for net in mdl["nets"]]
    pred = float(np.mean([ridge + v * t["resid_sd"] + t["resid_mu"] for v in z]))
    return pred, {"missing": [], "null_fields": null_fields, "ridge": ridge, "history_points_used": used_history,
                  "weather_from": grid[0].isoformat(), "weather_to": grid[-1].isoformat()}


def size_predict(meta, w, h, z=None, distance=None):
    if z is not None:
        f = meta["fusion"]
        x = np.array([w, h, z, w * z, h * z, max(w, h) * z])
        return float(((x - np.array(f["mean"])) / np.array(f["std"])) @ np.array(f["coef"]) + f["intercept"]), "fusion"
    r = meta["rgb_by_distance"].get(distance or "")
    if r is not None:
        return float(max(w, h) * r["slope"] + r["intercept"]), "rgb_by_distance"
    return None, None


# --------------------------------------------------------------------------- 저장소
class Store:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.Lock()
        self.db.executescript("""
            create table if not exists events(id text primary key, received_at text, endpoint text, request_id text,
                source_id text, sample_id text, observed_at text, status text, http integer, latency_ms real,
                model_version text, flags text, image_ref text, response text);
            create unique index if not exists ix_req on events(endpoint, request_id);
            create table if not exists alerts(id integer primary key autoincrement, source_id text, task text, cls text,
                event_time text, confidence real, event_id text, model_version text, suppressed integer default 0);
            create table if not exists latest(endpoint text, source_id text, observed_at text, primary key(endpoint, source_id));
            create table if not exists counters(name text primary key, value integer);
            create table if not exists al_batches(id integer primary key autoincrement, created_at text, task text, model_version text,
                n integer, items text, status text default 'open', trained_version text);
        """)

    def q(self, sql, args=()):
        with self.lock:
            cur = self.db.execute(sql, args)
            rows = cur.fetchall()
            self.db.commit()
            return rows

    def bump(self, name, by=1):
        self.q("insert into counters(name, value) values(?, ?) on conflict(name) do update set value = value + ?", (name, by, by))


# --------------------------------------------------------------------------- 서비스
class Service:
    def __init__(self, db, device, image_dir):
        self.reg = Registry(device)
        self.store = Store(db)
        self.image_dir = Path(image_dir)
        self.image_dir.mkdir(parents=True, exist_ok=True)
        self.started = datetime.now().isoformat(timespec="seconds")
        self.run_selftest()

    # ---- 시작할 때: 내보낸 모델이 내보낼 때와 같은 값을 내는지 확인
    def run_selftest(self):
        out = {}
        sm = self.reg.meta["sensor_v1"]
        cases = json.loads((Path(sm["dir"]) / "selftest.json").read_text(encoding="utf-8"))
        diffs = []
        for c in cases:
            weather = {datetime.fromisoformat(w["time"]): w for w in c["weather"]}
            flower = {datetime.fromisoformat(f["time"]): f["value"] for f in c["flower_temperature"]}
            pred, _ = sensor_predict(self.reg, "sensor_v1", c["task"], datetime.fromisoformat(c["observed_at"]), weather, flower)
            diffs.append(abs(pred - c["expected"]))
        out["sensor_v1"] = {"cases": len(cases), "max_abs_diff": max(diffs), "pass": max(diffs) < 1e-2}
        zm = self.reg.meta["size_v1"]
        d = [abs(size_predict(zm, c["w"], c["h"], c["z"])[0] - c["expected"]) for c in zm["selftest"]]
        out["size_v1"] = {"cases": len(d), "max_abs_diff": max(d), "pass": max(d) < 1e-6}
        from PIL import Image
        for v in self.reg.versions("leaf"):  # 내보낼 때의 검증 표본 확률과 비교
            d = [float(np.abs(self.leaf_probs(v, Image.open(ROOT / c["file"]).convert("RGB")) - np.array(c["expected"])).max())
                 for c in self.reg.meta[v]["selftest"]]
            out[v] = {"cases": len(d), "max_abs_diff": max(d), "pass": max(d) < 2e-2}
        for v in self.reg.versions("grade"):  # 기대값은 저장된 특징(묶음 추론, float16)으로 계산한 확률
            d = []
            for c in self.reg.meta[v]["selftest"]:
                img = Image.open(ROOT / c["image_ref"]).convert("RGB")
                d.append(float(np.abs(self.grade_probs(v, img, c["sensors"])[0] - np.array(c["expected_fusion"])).max()))
                d.append(float(np.abs(self.grade_probs(v, img, None)[0] - np.array(c["expected_image_only"])).max()))
            out[v] = {"cases": len(d), "max_abs_diff": max(d), "pass": max(d) < 3e-2}
        self.reg.selftest = out

    def leaf_probs(self, version, img):
        import torch
        m = self.reg.meta[version]
        x = np.asarray(img.resize((m["size"], m["size"]), 2), dtype=np.float32) / 255.0  # 2 = 쌍선형(학습 때의 Resize 기본값)
        x = torch.from_numpy(((x - np.array(m["mean"], dtype=np.float32)) / np.array(m["std"], dtype=np.float32)).transpose(2, 0, 1))[None]
        dev = self.reg.torch_device()
        with self.reg.lock, torch.no_grad(), torch.autocast(dev.type):
            return torch.softmax(self.reg.leaf(version)(x.to(dev)).float(), 1).cpu().numpy()[0].astype(np.float64)

    def grade_probs(self, version, img, sensors):
        """(확률, 방식). 센서 7항목이 모두 있으면 후기 융합, 아니면 영상 단독."""
        import torch
        m = self.reg.meta[version]
        g = self.reg.grade(version)
        dev = self.reg.torch_device()
        with self.reg.lock, torch.no_grad(), torch.autocast(dev.type):
            e = g["net"](g["tf"](img)[None].to(dev)).float().cpu().numpy()[0].astype(np.float64)
        w = g["w"]
        x = ((e - w["sc_mean"]) / w["sc_scale"] - w["pca_mean"]) @ w["pca_components"].T
        pi = softmax(((x - w["zi_mean"]) / w["zi_scale"]) @ w["img_coef"].T + w["img_intercept"])
        if sensors is None:
            return pi, "image_only"
        s = np.array([float(sensors[k]) for k in m["sensors"]])
        ps = softmax(((s - w["zs_mean"]) / w["zs_scale"]) @ w["sen_coef"].T + w["sen_intercept"])
        return softmax(np.log(pi + 1e-9) + m["late_w"] * np.log(ps + 1e-9)), "late_fusion"

    # ---- 공통 처리
    def common(self, endpoint, body):
        for k in ("request_id", "source_id", "observed_at"):
            if not body.get(k):
                raise ApiError(400, "missing_field", f"{k} 가 필요하다")
        observed = parse_time(body["observed_at"], "observed_at")
        available = parse_time(body["available_at"], "available_at") if body.get("available_at") else observed
        flags = {"duplicate": False, "out_of_order": False, "late_seconds": max(0.0, (available - observed).total_seconds())}
        last = self.store.q("select observed_at from latest where endpoint=? and source_id=?", (endpoint, body["source_id"]))
        if last and observed < datetime.fromisoformat(last[0][0]):
            flags["out_of_order"] = True
        return observed, flags

    def handle(self, endpoint, body, fn):
        t0 = time.perf_counter()
        rid = body.get("request_id")
        if rid:
            old = self.store.q("select response, http from events where endpoint=? and request_id=?", (endpoint, rid))
            if old:
                self.store.bump("duplicate_requests")
                resp = json.loads(old[0][0])
                resp["flags"] = {**resp.get("flags", {}), "duplicate": True}
                return old[0][1], resp
        event_id = uuid.uuid4().hex[:16]
        image_ref, version, flags, observed = None, None, {}, None
        try:
            observed, flags = self.common(endpoint, body)
            resp, image_ref = fn(body, observed, flags, event_id)
            http = 200
        except ApiError as e:
            http, resp = e.http, {"status": "error", "error": {"code": e.code, "message": e.message}}
        except Exception as e:  # 예상하지 못한 오류도 서버를 멈추지 않는다
            http, resp = 500, {"status": "error", "error": {"code": "internal", "message": f"{type(e).__name__}: {e}"}}
        resp.update({"event_id": event_id, "request_id": rid, "source_id": body.get("source_id"),
                     "sample_id": body.get("sample_id"), "observed_at": body.get("observed_at"),
                     "flags": {**flags, **resp.get("flags", {})}})
        version = resp.get("model_version")
        latency = (time.perf_counter() - t0) * 1000
        resp["latency_ms"] = round(latency, 2)
        try:
            self.store.q("insert into events values(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                         (event_id, datetime.now().isoformat(timespec="milliseconds"), endpoint, rid or event_id,
                          body.get("source_id"), body.get("sample_id"), body.get("observed_at"), resp["status"], http, latency,
                          version, json.dumps(resp["flags"]), image_ref, json.dumps(resp, ensure_ascii=False)))
        except sqlite3.IntegrityError:  # 같은 request_id가 동시에 들어온 경우
            old = self.store.q("select response, http from events where endpoint=? and request_id=?", (endpoint, rid))
            resp = json.loads(old[0][0])
            resp["flags"] = {**resp.get("flags", {}), "duplicate": True}
            return old[0][1], resp
        if http == 200 and observed is not None and not flags.get("out_of_order"):
            self.store.q("insert into latest values(?,?,?) on conflict(endpoint, source_id) do update set observed_at=excluded.observed_at",
                         (endpoint, body["source_id"], observed.isoformat()))
        return http, resp

    # ---- 탐지
    def read_image(self, body, event_id, upright=False):
        """upright: 촬영 방향 정보(EXIF)대로 영상을 돌린다. 탐지 모델은 방향을 적용한 영상으로 학습·평가했다."""
        from PIL import Image, ImageOps
        if body.get("image_b64"):
            try:
                raw = base64.b64decode(body["image_b64"], validate=True)
            except Exception:
                raise ApiError(422, "corrupt_image", "image_b64 를 풀 수 없다")
            ref = self.image_dir / f"{event_id}.img"
            ref.write_bytes(raw)
        elif body.get("image_ref"):
            # 링크를 풀기 전의 경로가 허용 폴더 안인지 본다(".."은 먼저 정리한다)
            logical = Path(os.path.normpath(ROOT / str(body["image_ref"])))
            ref = logical.resolve()
            if not any(str(logical).startswith(str(r) + os.sep) for r in ALLOWED_IMAGE_ROOTS) or not ref.is_file():
                raise ApiError(400, "bad_image_ref", "image_ref 가 허용된 자료 폴더 안의 파일이 아니다")
            raw = ref.read_bytes()
        else:
            raise ApiError(400, "missing_field", "image_b64 또는 image_ref 가 필요하다")
        try:
            img = Image.open(io.BytesIO(raw))
            img.load()
            if upright:
                img = ImageOps.exif_transpose(img)
            img = img.convert("RGB")
        except Exception:
            raise ApiError(422, "corrupt_image", "영상을 읽을 수 없다")
        return img, ref

    def detect(self, body, observed, flags, event_id):
        task = body.get("task")
        if task not in DETECT_TASKS:
            raise ApiError(400, "bad_task", "task 는 scab 또는 fireblight 여야 한다")
        img, ref = self.read_image(body, event_id, upright=True)
        version = self.reg.active[task]
        meta = self.reg.meta[version]
        with self.reg.lock:
            pb, ps, pc = self.reg.detect_boxes(version, img)
        names = {int(k): v for k, v in meta["names"].items()}
        boxes = [{"class": names[int(c)], "confidence": round(float(p), 4), "xyxy": [round(float(v), 1) for v in xy]}
                 for c, p, xy in zip(pc, ps, pb)]
        conf = [b["confidence"] for b in boxes]
        alert_boxes = [b for b in boxes if b["confidence"] >= meta["alert_conf"]]
        alerts = [] if flags["duplicate"] else self.raise_alerts(body["source_id"], task, alert_boxes, observed, event_id, version)
        resp = {"status": "ok", "task": task, "model_version": version, "image_size": [img.width, img.height],
                "boxes": boxes, "n_boxes": len(boxes), "n_alert_boxes": len(alert_boxes),
                "uncertainty": round(float(np.mean([1 - c for c in conf])), 4) if conf else 1.0,
                "confidence": round(max(conf), 4) if conf else None, "valid_until": body["observed_at"], "missing": [],
                "alerts": alerts,
                "basis": {"kind": "현재 영상의 증상 탐지(미래 발병 예측이 아님)", "alert_conf": meta["alert_conf"],
                          "alert_conf_rule": meta["alert_conf_rule"], "listed_conf": LIST_CONF, "trained_on": meta["trained_on"],
                          "val_map50": round(meta["val"]["map50"], 3),
                          "model_kind": f"{len(meta['members'])}개 모델 묶음" if meta.get("kind") == "ensemble" else "단일 모델"}}
        return resp, str(ref)

    # ---- 잎 병해 분류
    def leaf(self, body, observed, flags, event_id):
        img, ref = self.read_image(body, event_id)
        version = self.reg.active["leaf"]
        meta = self.reg.meta[version]
        p = self.leaf_probs(version, img)
        k = int(p.argmax())
        cls = meta["classes"][k]
        diseased = cls != meta["healthy_class"]
        alerts = self.raise_alerts(body["source_id"], "leaf", [{"class": cls, "confidence": round(float(p[k]), 4)}], observed,
                                   event_id, version) if diseased else []
        return {"status": "ok", "task": "leaf", "model_version": version, "image_size": [img.width, img.height],
                "predicted": cls, "confidence": round(float(p[k]), 4),
                "probabilities": {c: round(float(v), 4) for c, v in zip(meta["classes"], p)},
                "uncertainty": round(float(-(p * np.log(p + 1e-12)).sum()), 4), "valid_until": body["observed_at"],
                "missing": [], "alerts": alerts,
                "expected_error": {"macro_f1_on_validation": round(meta["val"]["macro_f1"], 3)},
                "basis": {"kind": "현재 잎 영상의 병해 분류(미래 발병 예측이 아님)", "alert_rule": meta["alert_rule"],
                          "uncertainty": "예측 확률의 엔트로피", "trained_on": meta["trained_on"],
                          "labelled_images": meta["adaptation"]["labelled_images"]}}, str(ref)

    # ---- 당도 등급(영상·센서)
    def grade(self, body, observed, flags, event_id):
        img, ref = self.read_image(body, event_id)
        version = self.reg.active["grade"]
        meta = self.reg.meta[version]
        given = body.get("sensors") or {}
        missing = [k for k in meta["sensors"] if not isinstance(given.get(k), (int, float))]
        p, mode = self.grade_probs(version, img, None if missing else given)
        k = int(p.argmax())
        cv = meta["farm_excluded_cross_fold"]
        return {"status": "degraded" if missing else "ok", "model_version": version, "grade": meta["grades"][k],
                "confidence": round(float(p[k]), 4), "probabilities": {g: round(float(v), 4) for g, v in zip(meta["grades"], p)},
                "valid_until": body["observed_at"], "missing": missing,
                "expected_error": {"macro_f1_farm_excluded": round(cv["macro_f1_image" if missing else "macro_f1_late"], 3)},
                "basis": {"kind": "당도 등급 추정(NIR 판독 구간. 생육단계·병해가 아님)",
                          "mode": "영상 단독(센서 없음)" if missing else "영상·센서 후기 융합",
                          "sensor_weight": 0.0 if missing else meta["late_w"], "trained_on": meta["trained_on"],
                          "validated_on": meta["validated_on"]}}, str(ref)

    def raise_alerts(self, source, task, boxes, observed, event_id, version):
        out = []
        best = {}
        for b in boxes:
            if b["class"] not in best or b["confidence"] > best[b["class"]]:
                best[b["class"]] = b["confidence"]
        for cls, conf in sorted(best.items()):
            lo, hi = (observed - timedelta(hours=SUPPRESS_HOURS)).isoformat(), (observed + timedelta(hours=SUPPRESS_HOURS)).isoformat()
            prev = self.store.q("select id from alerts where source_id=? and task=? and cls=? and event_time>? and event_time<? order by id limit 1",
                                (source, task, cls, lo, hi))
            if prev:
                self.store.q("update alerts set suppressed = suppressed + 1 where id=?", (prev[0][0],))
                self.store.bump("suppressed_alerts")
                out.append({"class": cls, "confidence": conf, "new": False, "alert_id": prev[0][0]})
            else:
                self.store.q("insert into alerts(source_id, task, cls, event_time, confidence, event_id, model_version) values(?,?,?,?,?,?,?)",
                             (source, task, cls, observed.isoformat(), conf, event_id, version))
                aid = self.store.q("select max(id) from alerts")[0][0]
                out.append({"class": cls, "confidence": conf, "new": True, "alert_id": aid})
        return out

    # ---- 꽃 온도
    def sensor(self, body, observed, flags, event_id):
        task = body.get("task", "nowcast")
        version = self.reg.active["sensor"]
        meta = self.reg.meta[version]
        weather, flower, not_yet = {}, {}, 0
        for w in body.get("weather", []):
            t = parse_time(w.get("time"), "weather.time")
            avail = parse_time(w["available_at"], "weather.available_at") if w.get("available_at") else t
            if t <= observed and avail <= observed:
                weather[t] = w
            else:
                not_yet += 1
        for f in body.get("flower_temperature", []):
            t = parse_time(f.get("time"), "flower_temperature.time")
            avail = parse_time(f["available_at"], "flower_temperature.available_at") if f.get("available_at") else t
            if t <= observed and avail <= observed and f.get("value") is not None:
                flower[t] = float(f["value"])
            else:
                not_yet += 1
        with self.reg.lock:
            pred, info = sensor_predict(self.reg, version, task, observed, weather, flower)
        t = meta["tasks"][task]
        base = {"task": task, "model_version": version, "horizon_hours": t["horizon_hours"],
                "valid_until": (observed + timedelta(hours=t["horizon_hours"])).isoformat(),
                "missing": info["missing"], "inputs_not_available_yet": not_yet,
                "basis": {"kind": "꽃 온도 추정" if t["horizon_hours"] == 0 else f"{t['horizon_hours']}시간 뒤 꽃 온도 예측",
                          "model": "릿지 + 잔차 LSTM(시드 3개 평균)", "trained_on": meta["trained_on"],
                          "validated_on": meta["validated_on"]}}
        if pred is None:
            return {**base, "status": "not_available", "prediction": None, "expected_error": None,
                    "reason": "필요한 기상 기록이 없다. 값을 채워 넣지 않는다."}, None
        degraded = bool(info["null_fields"])
        base["basis"].update({"weather_from": info["weather_from"], "weather_to": info["weather_to"],
                              "flower_history_points": info["history_points_used"], "ridge_only": round(info["ridge"], 3)})
        return {**base, "status": "degraded" if degraded else "ok", "prediction": round(pred, 3), "unit": "degC",
                "expected_error": {"mae_on_validation": round(t["val_mae"], 3), "unit": "degC"},
                "missing": info["null_fields"]}, None

    # ---- 과실 직경
    def size(self, body, observed, flags, event_id):
        bbox = body.get("bbox")
        if not (isinstance(bbox, list) and len(bbox) == 4):
            raise ApiError(400, "missing_field", "bbox [x1, y1, x2, y2] 가 필요하다")
        w, h = abs(bbox[2] - bbox[0]), abs(bbox[3] - bbox[1])
        if w <= 0 or h <= 0:
            raise ApiError(400, "bad_bbox", "상자의 너비와 높이가 0보다 커야 한다")
        version = self.reg.active["size"]
        meta = self.reg.meta[version]
        z = body.get("depth_m")
        pred, mode = size_predict(meta, w, h, float(z) if z is not None else None, body.get("distance_group"))
        base = {"model_version": version, "valid_until": body["observed_at"],
                "basis": {"kind": "과실 직경 추정(수동 상자 기준)", "trained_on": meta["trained_on"], "validated_on": meta["validated_on"]}}
        if pred is None:
            return {**base, "status": "not_available", "diameter_mm": None, "missing": ["depth_m", "distance_group"],
                    "reason": "깊이값과 촬영 거리 구분이 모두 없다."}, None
        if mode == "fusion":
            err, status, missing = meta["fusion"]["val_mae_mm"], "ok", []
        else:
            err, status, missing = meta["rgb_by_distance"][body["distance_group"]]["val_mae"], "degraded", ["depth_m"]
        base["basis"]["mode"] = "RGB·깊이 융합" if mode == "fusion" else "RGB + 촬영 거리 구분(깊이 없음)"
        resp = {**base, "status": status, "diameter_mm": round(pred, 2), "missing": missing,
                "expected_error": {"mae_on_validation": round(err, 2), "unit": "mm"}, "change": None}
        prev = self.store.q("select observed_at, response from events where endpoint='size' and source_id=? and status in ('ok','degraded') "
                            "and observed_at<? order by observed_at desc limit 1", (body["source_id"], body["observed_at"]))
        if prev:
            p = json.loads(prev[0][1])
            days = (observed - datetime.fromisoformat(prev[0][0])).total_seconds() / 86400
            resp["change"] = {"since": prev[0][0], "days": round(days, 2), "change_mm": round(pred - p["diameter_mm"], 2),
                              "note": "직경 추정 오차가 짧은 기간의 변화량과 비슷한 크기다. 변화량은 참고값이다."}
        return resp, None

    def disease(self, body, observed, flags, event_id):
        return {"status": "not_evaluable", "model_version": None, "prediction": None, "valid_until": None, "missing": [],
                "reason": "영상·센서·개체별 발병일이 연결된 공개자료가 없어 3~7일 병해 예측 모델을 검증하지 못했다. 값을 내지 않는다.",
                "basis": {"kind": "3~7일 병해 예측", "requested_horizon_days": body.get("horizon_days", 7)}}, None

    # ---- 조회
    def summary(self):
        s = self.store
        ev = lambda where, n: [json.loads(r[0]) for r in s.q(f"select response from events where {where} order by received_at desc limit {n}")]
        lat = [r[0] for r in s.q("select latency_ms from events where http=200 and flags not like '%\"duplicate\": true%'")]
        by = s.q("select endpoint, status, count(*) from events group by endpoint, status")
        flag_count = lambda f: s.q(f"select count(*) from events where flags like '%\"{f}\": true%'")[0][0]
        counters = dict(s.q("select name, value from counters"))
        return {
            "started": self.started, "selftest": self.reg.selftest, "active": self.reg.active,
            "counts": [{"endpoint": e, "status": st, "n": n} for e, st, n in by],
            "total": s.q("select count(*) from events")[0][0],
            "ok_rate": (s.q("select count(*) from events where http=200")[0][0] / max(s.q("select count(*) from events")[0][0], 1)),
            "latency_ms": {"p50": float(np.percentile(lat, 50)) if lat else None, "p95": float(np.percentile(lat, 95)) if lat else None},
            # 지연 도착: 요청 자체가 늦게 온 경우 + 요청에 실린 센서 기록 일부가 아직 도착하지 않은 경우
            "flags": {"out_of_order": flag_count("out_of_order"),
                      "late": s.q("select count(*) from events where (flags like '%\"late_seconds\": %' and flags not like '%\"late_seconds\": 0.0%') "
                                  "or (response like '%\"inputs_not_available_yet\": %' and response not like '%\"inputs_not_available_yet\": 0,%')")[0][0],
                      "duplicate_requests": counters.get("duplicate_requests", 0), "suppressed_alerts": counters.get("suppressed_alerts", 0)},
            "detect": ev("endpoint='detect' and http=200", 6), "sensor": ev("endpoint='sensor' and http=200", 60),
            "size": ev("endpoint='size' and http=200", 60), "errors": ev("http<>200", 5),
            "leaf": ev("endpoint='leaf' and http=200", 8), "grade": ev("endpoint='grade' and http=200", 8),
            "adaptation": self.adaptation(),
            "alerts": [dict(zip(("id", "source_id", "task", "class", "event_time", "confidence", "event_id", "model_version", "suppressed"), r))
                       for r in s.q("select * from alerts order by id desc limit 20")],
            "al_candidates": [c for task in DETECT_TASKS + ("leaf",) for c in self.candidates(4, task)],
            "models": self.models(),
        }

    def candidates(self, n, task=None, version=None, with_empty=False, skip=()):
        """불확실성이 높은 순의 재학습 후보. 과제마다 불확실성의 정의가 다르므로(탐지: 1 − 신뢰도 평균, 잎: 엔트로피) 과제별로 본다.

        with_empty: 상자가 하나도 없는 영상(불확실성 1.0)도 넣는다. 액티브러닝 실험의 선정 규칙과 같다.
        """
        rows = self.store.q("select response from events where endpoint in ('detect','leaf') and http=200")
        items = []
        for r in (json.loads(x[0]) for x in rows):
            if (task and r["task"] != task) or (version and r["model_version"] != version):
                continue
            if r["task"] != "leaf" and r["n_boxes"] == 0 and not with_empty:
                continue
            if (r["sample_id"] or r["event_id"]) in skip:
                continue
            items.append({"event_id": r["event_id"], "source_id": r["source_id"], "sample_id": r["sample_id"], "task": r["task"],
                          "uncertainty": r["uncertainty"], "n_boxes": r.get("n_boxes"), "model_version": r["model_version"]})
        best = {}  # 같은 표본이 여러 번 들어왔으면 하나만 남긴다. 동점은 표본 이름 순
        for r in sorted(items, key=lambda r: (-r["uncertainty"], str(r["sample_id"] or r["event_id"]))):
            best.setdefault((r["task"], r["sample_id"] or r["event_id"]), r)
        return list(best.values())[:n]

    def batch_rows(self, task=None):
        cols = ("batch_id", "created_at", "task", "model_version", "n", "items", "status", "trained_version")
        rows = [dict(zip(cols, r)) for r in self.store.q("select * from al_batches order by id")]
        for r in rows:
            r["items"] = json.loads(r["items"])
        return [r for r in rows if not task or r["task"] == task]

    def make_batch(self, body):
        """사용 중인 버전이 처리한 영상에서 라벨 작업 묶음을 만든다(설계 7-2절)."""
        task = body.get("task")
        if task not in DETECT_TASKS + ("leaf",):
            raise ApiError(400, "bad_task", "task 는 scab, fireblight, leaf 중 하나여야 한다")
        try:
            n = int(body.get("n", 20))
        except (TypeError, ValueError):
            raise ApiError(400, "bad_n", "n 은 정수여야 한다")
        if n < 1:
            raise ApiError(400, "bad_n", "n 은 1 이상이어야 한다")
        version = self.reg.active[task]
        done = {i["sample_id"] or i["event_id"] for b in self.batch_rows(task) for i in b["items"]}
        items = self.candidates(n, task, version, with_empty=True, skip=done)
        if not items:
            return {"status": "not_available", "task": task, "model_version": version, "items": [],
                    "reason": "사용 중인 버전이 처리한 영상 가운데 묶음에 넣을 것이 없다."}
        self.store.q("insert into al_batches(created_at, task, model_version, n, items) values(?,?,?,?,?)",
                     (datetime.now().isoformat(timespec="seconds"), task, version, len(items), json.dumps(items, ensure_ascii=False)))
        bid = self.store.q("select max(id) from al_batches")[0][0]
        return {"status": "ok", "batch_id": bid, "task": task, "model_version": version, "n": len(items), "items": items,
                "rule": "불확실성 높은 순, 동점은 표본 이름 순, 이전 묶음에 든 표본 제외"}

    def close_batch(self, body):
        version = body.get("trained_version")
        rows = self.store.q("select task from al_batches where id=?", (body.get("batch_id"),))
        if not rows or version not in self.reg.versions(rows[0][0]):
            raise ApiError(400, "bad_batch", "batch_id 또는 trained_version 이 등록된 것이 아니다")
        self.store.q("update al_batches set status='used', trained_version=? where id=?", (version, body["batch_id"]))
        return {"status": "ok", "batch_id": body["batch_id"], "trained_version": version}

    def adaptation(self):
        """계열별 회차·라벨 수·검증 성능과 라벨 작업 묶음 기록."""
        lines = {}
        for v, m in self.reg.meta.items():
            a = m.get("adaptation")
            if a:
                lines.setdefault(a["lineage"], []).append(
                    {"version": v, "task": m["task"], "round": a["round"], "labelled_images": a["labelled_images"],
                     "pool_images": a["pool_images"], "selection": a["selection"], "validation": m["val"],
                     "active": self.reg.active.get(m["task"]) == v})
        batches = [{k: v for k, v in b.items() if k != "items"} for b in self.batch_rows()]
        return {"lineages": {k: sorted(v, key=lambda r: r["round"]) for k, v in sorted(lines.items())}, "batches": batches}

    def models(self):
        out = []
        for task in TASKS:
            for v in self.reg.versions(task):
                m = self.reg.meta[v]
                val = m.get("val") or {k: t["val_mae"] for k, t in m.get("tasks", {}).items()} or {"fusion_mae_mm": m["fusion"]["val_mae_mm"]}
                out.append({"task": task, "version": v, "active": self.reg.active[task] == v, "note": m.get("note", ""),
                            "trained_on": m.get("trained_on"), "validation": val})
        return out

    def activate(self, body):
        task, version = body.get("task"), body.get("version")
        if task not in self.reg.active or version not in self.reg.versions(task):
            raise ApiError(400, "bad_model", "task 와 version 이 등록된 모델이 아니다")
        before = self.reg.active[task]
        self.reg.active[task] = version
        return {"status": "ok", "task": task, "previous": before, "active": version}

    def reload(self):
        with self.reg.lock:
            added = self.reg.reload()
        return {"status": "ok", "added": added, "versions": len(self.reg.meta)}


# --------------------------------------------------------------------------- HTTP
def make_handler(svc):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def send(self, http, obj=None, raw=None, ctype="application/json; charset=utf-8"):
            data = raw if raw is not None else json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(http)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            try:
                if u.path in ("/", "/index.html"):
                    return self.send(200, raw=(STATIC / "index.html").read_bytes(), ctype="text/html; charset=utf-8")
                if u.path == "/v1/health":
                    ok = all(v["pass"] for v in svc.reg.selftest.values())
                    return self.send(200, {"status": "ok" if ok else "degraded", "started": svc.started, "selftest": svc.reg.selftest,
                                           "active": svc.reg.active})
                if u.path == "/v1/summary":
                    return self.send(200, svc.summary())
                if u.path == "/v1/models":
                    return self.send(200, {"models": svc.models()})
                if u.path == "/v1/alerts":
                    return self.send(200, {"alerts": svc.summary()["alerts"]})
                if u.path == "/v1/al/candidates":
                    return self.send(200, {"candidates": svc.candidates(int(q.get("n", ["20"])[0]), q.get("task", [None])[0])})
                if u.path == "/v1/al/batches":
                    return self.send(200, {"batches": svc.batch_rows(q.get("task", [None])[0])})
                if u.path == "/v1/adaptation":
                    return self.send(200, svc.adaptation())
                if u.path == "/v1/history":
                    rows = svc.store.q("select response from events order by received_at desc limit ?", (int(q.get("n", ["100"])[0]),))
                    return self.send(200, {"events": [json.loads(r[0]) for r in rows]})
                if u.path == "/v1/image":
                    r = svc.store.q("select image_ref from events where id=?", (q.get("event_id", [""])[0],))
                    if not r or not r[0][0] or not Path(r[0][0]).exists():
                        return self.send(404, {"status": "error", "error": {"code": "not_found", "message": "영상이 없다"}})
                    return self.send(200, raw=Path(r[0][0]).read_bytes(), ctype="image/jpeg")
                self.send(404, {"status": "error", "error": {"code": "not_found", "message": u.path}})
            except Exception as e:
                self.send(500, {"status": "error", "error": {"code": "internal", "message": f"{type(e).__name__}: {e}"}})

        def do_POST(self):
            u = urlparse(self.path)
            try:
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n) or b"{}")
                if not isinstance(body, dict):
                    raise ValueError
            except Exception:
                return self.send(400, {"status": "error", "error": {"code": "bad_json", "message": "본문을 JSON 객체로 읽을 수 없다"}})
            routes = {"/v1/detect": ("detect", svc.detect), "/v1/sensor/forecast": ("sensor", svc.sensor),
                      "/v1/fruit/size": ("size", svc.size), "/v1/disease/forecast": ("disease", svc.disease),
                      "/v1/leaf/classify": ("leaf", svc.leaf), "/v1/fruit/grade": ("grade", svc.grade)}
            plain = {"/v1/models/activate": svc.activate, "/v1/models/reload": lambda b: svc.reload(),
                     "/v1/al/batches": svc.make_batch, "/v1/al/batches/close": svc.close_batch}
            try:
                if u.path in routes:
                    name, fn = routes[u.path]
                    http, resp = svc.handle(name, body, fn)
                    return self.send(http, resp)
                if u.path in plain:
                    return self.send(200, plain[u.path](body))
                self.send(404, {"status": "error", "error": {"code": "not_found", "message": u.path}})
            except ApiError as e:
                self.send(e.http, {"status": "error", "error": {"code": e.code, "message": e.message}})
            except Exception as e:
                self.send(500, {"status": "error", "error": {"code": "internal", "message": f"{type(e).__name__}: {e}"}})

    return H


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--db", default=str(ROOT / "service_data" / "run.sqlite"))
    ap.add_argument("--device", default="0")
    ap.add_argument("--images", default="", help="올라온 영상을 둘 폴더(기본: DB 옆의 images)")
    a = ap.parse_args()
    # torch 와 ultralytics 가 GPU 번호를 서로 다르게 해석하지 않도록, 쓸 GPU 한 장만 보이게 한 뒤 0번으로 쓴다.
    # (torch 를 불러오기 전에 정해야 한다. 이 파일은 torch 를 함수 안에서만 불러온다.)
    if a.device != "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = str(int(a.device))
    device = "cpu" if a.device == "cpu" else 0
    svc = Service(a.db, device, a.images or Path(a.db).parent / "images")
    print("selftest", json.dumps(svc.reg.selftest), flush=True)
    print("active", svc.reg.active, flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(svc)).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
