"""공개자료 재생과 통제 시나리오(S1~S7). 설계는 docs/API_화면_설계.md 4절. 서버에서 실행한다(표준 라이브러리만 사용).

검증 분할 자료만 재생한다. 정확도 평가가 아니라 시스템 동작 확인이다.

실행: python service/replay.py --base http://127.0.0.1:8765 --out ~/apple_p3/service_data/replay_1.json
      python service/replay.py --compare a.json b.json      (S8 재현 일치)
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path.home() / "apple_p3"
N_DETECT = 40  # 자료별 재생 영상 수
VOLATILE = ("event_id", "latency_ms")


class Client:
    def __init__(self, base):
        self.base, self.wall = base, []

    def post(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                http, data = r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            http, data = e.code, json.loads(e.read())
        self.wall.append((time.perf_counter() - t0) * 1000)
        return http, data

    def get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=60) as r:
            return json.loads(r.read())


def norm(resp):
    return {k: v for k, v in resp.items() if k not in VOLATILE}


# --------------------------------------------------------------------------- 재생 자료
def detect_requests():
    out = []
    files = sorted((ROOT / "yolo" / "optima" / "images" / "val").iterdir())[:N_DETECT]
    for p in files:
        t = datetime.strptime(p.stem[:17], "%y_%m_%dT%H_%M_%S")
        out.append({"request_id": f"det-optima-{p.stem}", "source_id": "optima_cam", "sample_id": p.name, "observed_at": t.isoformat(),
                    "task": "scab", "image_ref": f"yolo/optima/images/val/{p.name}"})
    files = sorted((ROOT / "yolo" / "erwiam_within" / "images" / "val").iterdir())[:N_DETECT]
    for i, p in enumerate(files):
        # 파일명에는 날짜만 있다. 재생 순서를 초 단위로 붙인다(시뮬레이션 조건).
        day = datetime.strptime(p.name[:8], "%Y%m%d")
        out.append({"request_id": f"det-erwiam-{p.stem}", "source_id": f"erwiam_{p.name[:8]}", "sample_id": p.name,
                    "observed_at": (day + timedelta(hours=10, seconds=10 * i)).isoformat(), "task": "fireblight",
                    "image_ref": f"yolo/erwiam_within/images/val/{p.name}"})
    return out


def load_sensor():
    src = ROOT / "data" / "flower_micrometeorology"
    weather = {}
    for r in csv.DictReader(open(src / "Weather_Station_Data.csv", encoding="utf-8-sig"), delimiter=";"):
        t = datetime.strptime(r["Date"], "%Y-%m-%d %H:%M")
        rec = {"time": t.isoformat(), "WindDir": float(r["WindDir"]), "Cloud_Cover": r["Cloud_Cover"]}
        for c in ("Max_Temperature", "Min_Temperature", "Mean_Temperature", "Relative_Humidity", "Precipitation", "Solar_Radiation",
                  "Wind", "Artificial_Solar_Radiation"):
            rec[c] = float(r[c]) if r[c] != "" else None
        weather[t] = rec
    flower = {}
    for r in csv.DictReader(open(src / "Thermocouple_Data.csv", encoding="utf-8-sig"), delimiter=";"):
        vals = [float(v) for k, v in r.items() if k.startswith("Temp_C_Avg") and v != ""]
        if vals:
            flower[datetime.strptime(r["Date"], "%Y-%m-%d %H:%M")] = sum(vals) / len(vals)
    return weather, flower


def sensor_body(weather, flower, t, task, rid):
    floor = t.replace(minute=0, second=0, microsecond=0)
    w = [weather[floor - timedelta(hours=k)] for k in range(23, -1, -1) if floor - timedelta(hours=k) in weather]
    f = [{"time": (t - timedelta(hours=k)).isoformat(), "value": flower[t - timedelta(hours=k)]}
         for k in range(23, -1, -1) if t - timedelta(hours=k) in flower]
    return {"request_id": rid, "source_id": "flower_station", "sample_id": t.isoformat(), "observed_at": t.isoformat(),
            "task": task, "weather": w, "flower_temperature": f if task != "nowcast" else []}


def sensor_requests(weather, flower):
    out = []
    t = datetime(2019, 5, 24, 12, 0)  # 검증 기간 안, 입력창 24시간이 모두 검증 기간에 들어가는 시점부터
    while t <= datetime(2019, 5, 30, 20, 0):
        if t in flower:
            for task in ("nowcast", "fc1h", "fc3h"):
                out.append(sensor_body(weather, flower, t, task, f"sen-{task}-{t.isoformat()}"))
        t += timedelta(hours=2)
    return out


def size_requests():
    rows = [r for r in csv.DictReader(open(ROOT / "data" / "ecopom_features.csv", encoding="utf-8")) if r["tree"] == "P2"]
    rows.sort(key=lambda r: (r["date"], r["fruit"], r["distance"], r["view"]))
    out = []
    for r in rows:
        t = datetime.strptime(r["date"], "%Y_%m_%d") + timedelta(hours=10)
        out.append({"request_id": f"size-{r['object_id']}", "source_id": f"P2_{r['fruit']}_{r['distance']}_{r['view']}",
                    "sample_id": str(r["object_id"]), "observed_at": t.isoformat(), "bbox": [0, 0, float(r["w"]), float(r["h"])],
                    "depth_m": float(r["z"]), "distance_group": r["distance"]})
    return out


def leaf_requests():
    rows = [r for r in csv.DictReader(open(ROOT / "splits" / "plantvillage_apple_rgb.csv", encoding="utf-8")) if r["split"] == "val"]
    rows = rows[:: max(1, len(rows) // N_DETECT)][:N_DETECT]  # 세 클래스가 고루 들어가게 건너뛰며 고른다
    t0 = datetime(2021, 6, 1, 9, 0)  # 자료에 촬영 시각이 없다. 재생 순서를 분 단위로 붙인다(시뮬레이션 조건).
    return [{"request_id": f"leaf-{i}", "source_id": f"leaf_cam_{i % 4}", "sample_id": Path(r["relative_path"]).name,
             "observed_at": (t0 + timedelta(minutes=i)).isoformat(), "image_ref": f"data/plantvillage_apple/{r['relative_path']}"}
            for i, r in enumerate(rows)]


def grade_requests():
    """겹 0 구성의 검증 과원 과실. 과실 크롭과 그 영상행의 센서 7항목을 함께 보낸다."""
    meta = json.loads((ROOT / "service_models" / "grade_v1" / "meta.json").read_text(encoding="utf-8"))
    files = {}
    for part in ("train", "val"):
        for r in csv.DictReader(open(Path.home() / "apple_smartfarm" / "data" / "crops" / f"{part}_meta.csv", encoding="utf-8")):
            files[r["objkey"]] = r["file"].split("/crops/", 1)[1]
    rows = sorted((r for r in csv.DictReader(open(ROOT / "fusion" / "jangsu_meta.csv", encoding="utf-8")) if r["pos"] in meta["val_farms"]),
                  key=lambda r: (r["date"], r["objkey"]))
    rows = rows[:: max(1, len(rows) // N_DETECT)][:N_DETECT]
    return [{"request_id": f"grade-{r['objkey']}", "source_id": f"jangsu_{r['pos']}_{r['kind']}_{r['tree']}", "sample_id": r["objkey"],
             "observed_at": (datetime.strptime(r["date"], "%Y%m%d") + timedelta(hours=10, seconds=i)).isoformat(),
             "image_ref": f"data/jangsu_crops/{files[r['objkey']]}", "sensors": {s: float(r[s]) for s in meta["sensors"]}}
            for i, r in enumerate(rows)]


def adaptation_cycle(c):
    """S9: 서비스 기능만으로 액티브러닝 실험의 적응 주기를 두 번 밟는다(설계 7-3절)."""
    import shutil
    stage, models = ROOT / "service_models_staging", ROOT / "service_models"
    pool = sorted(p.name for p in (ROOT / "yolo" / "erwiam_within" / "images" / "train").iterdir())
    initial = {Path(x).name for x in (ROOT / "runs" / "al_detection" / "s0" / "r0_train.txt").read_text().split()}
    rest = [n for n in pool if n not in initial]
    out = {"pool_images": len(pool), "initial_labelled": len(initial), "rounds": []}
    c.post("/v1/models/activate", {"task": "fireblight", "version": "detect_fireblight_al_r0"})
    good = True
    for rnd in (1, 2):
        before = f"detect_fireblight_al_r{rnd - 1}"
        after = f"detect_fireblight_al_r{rnd}"
        seen = 0
        for i, n in enumerate(rest):
            day = datetime.strptime(n[:8], "%Y%m%d")
            http, r = c.post("/v1/detect", {"request_id": f"s9-r{rnd}-{n}", "source_id": f"erwiam_pool_{n[:8]}", "sample_id": n,
                                            "observed_at": (day + timedelta(hours=8, seconds=10 * i)).isoformat(), "task": "fireblight",
                                            "image_ref": f"yolo/erwiam_within/images/train/{n}"})
            seen += int(http == 200 and r["model_version"] == before)
        want = json.loads((stage / after / "meta.json").read_text(encoding="utf-8"))["adaptation"]["acquired"]
        b = c.post("/v1/al/batches", {"task": "fireblight", "n": len(want)})[1]
        got = [x["sample_id"] for x in b["items"]]
        u = [x["uncertainty"] for x in b["items"]]
        overlap = len(set(got) & set(want)) / len(want)
        listed_before = after in {m["version"] for m in c.get("/v1/models")["models"]}
        shutil.copytree(stage / after, models / after)
        added = c.post("/v1/models/reload", {})[1]["added"]
        closed = c.post("/v1/al/batches/close", {"batch_id": b["batch_id"], "trained_version": after})[1]
        c.post("/v1/models/activate", {"task": "fireblight", "version": after})
        r2 = c.post("/v1/detect", {"request_id": f"s9-after-r{rnd}", "source_id": "erwiam_pool_check", "sample_id": f"check-{rnd}",
                                   "observed_at": f"2022-07-0{rnd}T12:00:00", "task": "fireblight",
                                   "image_ref": f"yolo/erwiam_within/images/val/{sorted((ROOT / 'yolo' / 'erwiam_within' / 'images' / 'val').iterdir())[0].name}"})[1]
        step = {"round": rnd, "sent": len(rest), "processed_by_active_version": seen, "batch_size": len(got), "batch_model": b["model_version"],
                "sorted_by_uncertainty": u == sorted(u, reverse=True), "without_detection_in_batch": sum(x["n_boxes"] == 0 for x in b["items"]),
                "overlap_with_experiment_selection": round(overlap, 4), "not_in_experiment_selection": sorted(set(got) - set(want)),
                "listed_before_reload": listed_before, "added_by_reload": added, "batch_closed_with": closed.get("trained_version"),
                "version_after_switch": r2["model_version"]}
        step["pass"] = bool(seen == len(rest) and len(got) == len(want) and b["model_version"] == before and step["sorted_by_uncertainty"]
                            and overlap >= 0.95 and not listed_before and added == [after] and r2["model_version"] == after)
        good &= step["pass"]
        out["rounds"].append(step)
        out[f"batch_{rnd}"] = got
        rest = [n for n in rest if n not in set(got)]
    ad = c.get("/v1/adaptation")
    line = ad["lineages"].get("erwiam_within_al_s0", [])
    hist = c.get("/v1/history?n=100000")["events"]
    out["lineage"] = [{k: x[k] for k in ("version", "round", "labelled_images", "active")} | {"val_map50": round(x["validation"]["map50"], 3)}
                      for x in line]
    out["batches"] = ad["batches"]
    out["earlier_events_kept"] = sum(1 for e in hist if e.get("model_version") == "detect_fireblight_al_r0")
    out["pass"] = bool(good and [x["labelled_images"] for x in line] == [271, 474, 677] and len(ad["batches"]) == 2
                       and all(x["status"] == "used" for x in ad["batches"]) and out["earlier_events_kept"] >= len(pool) - len(initial))
    return out


# --------------------------------------------------------------------------- 시나리오
def run(base, out_path):
    c = Client(base)
    health = c.get("/v1/health")
    report = {"base": base, "health": health, "scenarios": {}, "checks": {}}
    weather, flower = load_sensor()
    det, sen, siz = detect_requests(), sensor_requests(weather, flower), size_requests()
    lea, gra = leaf_requests(), grade_requests()
    ok = lambda cond: bool(cond)

    # S1 정상 입력
    t0 = time.perf_counter()
    s1 = []
    for path, reqs in (("/v1/detect", det), ("/v1/sensor/forecast", sen), ("/v1/fruit/size", siz), ("/v1/leaf/classify", lea),
                       ("/v1/fruit/grade", gra)):
        for b in reqs:
            http, r = c.post(path, b)
            s1.append({"path": path, "http": http, "response": norm(r), "latency_ms": r.get("latency_ms")})
    elapsed = time.perf_counter() - t0
    need = ("status", "model_version", "observed_at", "valid_until", "missing", "flags", "basis")
    lat = sorted(x["latency_ms"] for x in s1)
    pct = lambda v, p: v[min(len(v) - 1, int(round(p * (len(v) - 1))))]
    by = {}
    for x in s1:
        by.setdefault(x["path"], []).append(x["latency_ms"])
    report["scenarios"]["S1"] = {
        "requests": len(s1), "by_endpoint": {"detect": len(det), "sensor": len(sen), "size": len(siz), "leaf": len(lea), "grade": len(gra)},
        "active_versions": health["active"],
        "all_http_200": ok(all(x["http"] == 200 for x in s1)), "all_status_ok": ok(all(x["response"]["status"] == "ok" for x in s1)),
        "all_fields_present": ok(all(all(k in x["response"] for k in need) for x in s1)),
        "server_latency_ms": {"p50": pct(lat, 0.5), "p95": pct(lat, 0.95), "max": lat[-1]},
        "server_latency_ms_by_endpoint": {p: {"p50": pct(sorted(v), 0.5), "p95": pct(sorted(v), 0.95)} for p, v in by.items()},
        "client_wall_ms_p50": pct(sorted(c.wall), 0.5), "throughput_req_per_s": len(s1) / elapsed, "concurrency": 1}
    report["s1_responses"] = [x["response"] for x in s1]

    # S2 센서 누락
    t = datetime(2019, 5, 27, 14, 0)
    b = sensor_body(weather, flower, t, "fc1h", "s2-missing-hours")
    b["weather"] = [w for w in b["weather"] if w["time"] not in {(t - timedelta(hours=k)).isoformat() for k in (2, 3, 4)}]
    h1, r1 = c.post("/v1/sensor/forecast", b)
    b = sensor_body(weather, flower, t, "fc1h", "s2-null-field")
    b["weather"] = [dict(w) for w in b["weather"]]
    b["weather"][-1]["Solar_Radiation"] = None
    h2, r2 = c.post("/v1/sensor/forecast", b)
    h3, r3 = c.post("/v1/fruit/size", {"request_id": "s2-no-depth", "source_id": "s2_fruit", "observed_at": "2022-07-01T10:00:00",
                                       "bbox": [0, 0, 60, 58], "distance_group": "1_0m"})
    h4, r4 = c.post("/v1/fruit/size", {"request_id": "s2-no-depth-no-dist", "source_id": "s2_fruit", "observed_at": "2022-07-02T10:00:00",
                                       "bbox": [0, 0, 60, 58]})
    report["scenarios"]["S2"] = {
        "missing_weather_hours": {"status": r1["status"], "prediction": r1.get("prediction"), "missing": r1.get("missing")},
        "null_weather_field": {"status": r2["status"], "missing": r2.get("missing")},
        "size_without_depth": {"status": r3["status"], "mode": r3["basis"].get("mode"), "missing": r3.get("missing")},
        "size_without_depth_and_distance": {"status": r4["status"], "diameter_mm": r4.get("diameter_mm")},
        "pass": ok(r1["status"] == "not_available" and r1.get("prediction") is None and len(r1["missing"]) == 3
                   and r2["status"] == "degraded" and r3["status"] == "degraded" and r4["status"] == "not_available"
                   and r4.get("diameter_mm") is None)}
    # 당도 등급: 센서가 전혀 없거나 일부만 있으면 영상 단독으로 답한다
    g = {k: v for k, v in gra[0].items() if k != "sensors"}
    h5, r5 = c.post("/v1/fruit/grade", dict(g, request_id="s2-grade-no-sensor", observed_at="2021-12-01T10:00:00"))
    part = dict(list(gra[0]["sensors"].items())[:4])
    h6, r6 = c.post("/v1/fruit/grade", dict(g, request_id="s2-grade-partial-sensor", observed_at="2021-12-01T10:01:00", sensors=part))
    full = next(x["response"] for x in s1 if x["response"].get("request_id") == gra[0]["request_id"])
    report["scenarios"]["S2"].update({
        "grade_without_sensors": {"status": r5["status"], "mode": r5["basis"]["mode"], "missing": len(r5["missing"]), "grade": r5.get("grade")},
        "grade_with_partial_sensors": {"status": r6["status"], "mode": r6["basis"]["mode"], "missing": r6["missing"]},
        "grade_with_all_sensors": {"status": full["status"], "mode": full["basis"]["mode"]}})
    report["scenarios"]["S2"]["pass"] = ok(report["scenarios"]["S2"]["pass"] and r5["status"] == "degraded" and len(r5["missing"]) == 7
                                           and r6["status"] == "degraded" and len(r6["missing"]) == 3 and r5["probabilities"] == r6["probabilities"]
                                           and full["status"] == "ok")

    # S3 지연 도착: 최근 3시간의 기상 기록이 3시간 늦게 도착한다
    t = datetime(2019, 5, 28, 12, 0)
    late = sensor_body(weather, flower, t, "nowcast", "s3-before-arrival")
    late["weather"] = [dict(w) for w in late["weather"]]
    for w in late["weather"][-3:]:
        w["available_at"] = (datetime.fromisoformat(w["time"]) + timedelta(hours=3)).isoformat()
    h1, r1 = c.post("/v1/sensor/forecast", late)
    t2 = t + timedelta(hours=3)
    after = sensor_body(weather, flower, t2, "nowcast", "s3-after-arrival")
    after["weather"] = [dict(w) for w in after["weather"]]
    delayed = {w["time"] for w in late["weather"][-3:]}
    for w in after["weather"]:
        if w["time"] in delayed:  # 늦게 온 기록 세 개는 3시간 뒤에는 도착해 있다. 그 뒤의 기록은 제때 온다.
            w["available_at"] = (datetime.fromisoformat(w["time"]) + timedelta(hours=3)).isoformat()
    h2, r2 = c.post("/v1/sensor/forecast", after)
    report["scenarios"]["S3"] = {
        "before_arrival": {"status": r1["status"], "inputs_not_available_yet": r1.get("inputs_not_available_yet"), "prediction": r1.get("prediction")},
        "after_arrival": {"status": r2["status"], "inputs_not_available_yet": r2.get("inputs_not_available_yet"),
                          "prediction": r2.get("prediction")},
        "pass": ok(r1["status"] == "not_available" and r1.get("inputs_not_available_yet") == 3 and r1.get("prediction") is None
                   and r2["status"] == "ok" and r2.get("inputs_not_available_yet") == 0)}

    # S4 역순 입력
    old = dict(det[0], request_id="s4-older", observed_at=(datetime.fromisoformat(det[0]["observed_at"]) - timedelta(hours=1)).isoformat())
    h1, r1 = c.post("/v1/detect", old)
    last_obs = max(datetime.fromisoformat(d["observed_at"]) for d in det if d["source_id"] == det[0]["source_id"])
    new = dict(det[0], request_id="s4-newer", observed_at=(last_obs + timedelta(minutes=5)).isoformat())
    h2, r2 = c.post("/v1/detect", new)
    report["scenarios"]["S4"] = {"older_flagged": r1["flags"]["out_of_order"], "newer_flagged": r2["flags"]["out_of_order"],
                                 "older_status": r1["status"],
                                 "pass": ok(r1["flags"]["out_of_order"] is True and r2["flags"]["out_of_order"] is False and h1 == 200)}

    # S5 중복 요청
    before = c.get("/v1/summary")
    alerts_before = len(c.get("/v1/alerts")["alerts"])
    same = 0
    for b, x in zip(det[:20], [x for x in s1 if x["path"] == "/v1/detect"][:20]):
        http, r = c.post("/v1/detect", b)
        a, d = norm(r), dict(x["response"])
        dup = a["flags"].pop("duplicate")
        d["flags"] = {k: v for k, v in d["flags"].items() if k != "duplicate"}
        same += int(dup is True and a == d)
    after_s = c.get("/v1/summary")
    report["scenarios"]["S5"] = {"resent": 20, "identical_to_stored": same, "events_before": before["total"], "events_after": after_s["total"],
                                 "alerts_before": alerts_before, "alerts_after": len(c.get("/v1/alerts")["alerts"]),
                                 "suppressed_before": before["flags"]["suppressed_alerts"], "suppressed_after": after_s["flags"]["suppressed_alerts"],
                                 "pass": ok(same == 20 and before["total"] == after_s["total"]
                                            and before["flags"]["suppressed_alerts"] == after_s["flags"]["suppressed_alerts"])}

    # S6 손상 영상
    good = (ROOT / det[0]["image_ref"]).read_bytes()
    cases = {"not_an_image": base64.b64encode(b"this is not an image at all").decode(),
             "truncated_file": base64.b64encode(good[:2000]).decode(), "bad_base64": "@@@not-base64@@@"}
    res = {}
    for name, payload in cases.items():
        http, r = c.post("/v1/detect", {"request_id": f"s6-{name}", "source_id": "s6_cam", "observed_at": "2021-06-10T12:00:00",
                                        "task": "scab", "image_b64": payload})
        res[name] = {"http": http, "code": r.get("error", {}).get("code")}
    http, r = c.post("/v1/detect", {"request_id": "s6-after", "source_id": "s6_cam", "observed_at": "2021-06-10T12:01:00",
                                    "task": "scab", "image_b64": base64.b64encode(good).decode()})
    report["scenarios"]["S6"] = {"cases": res, "next_request": {"http": http, "status": r["status"]},
                                 "pass": ok(all(v["http"] == 422 for v in res.values()) and http == 200 and r["status"] == "ok")}

    # S7 모델 교체
    models = {m["version"]: m for m in c.get("/v1/models")["models"]}
    start = next(m["version"] for m in models.values() if m["task"] == "scab" and m["active"])
    other = next(v for v, m in models.items() if m["task"] == "scab" and not m["active"])
    c.post("/v1/models/activate", {"task": "scab", "version": other})
    h1, r1 = c.post("/v1/detect", dict(det[1], request_id="s7-after-switch"))
    hist = c.get("/v1/history?n=2000")["events"]
    kept = sum(1 for e in hist if e.get("model_version") == start)
    c.post("/v1/models/activate", {"task": "scab", "version": start})
    h2, r2 = c.post("/v1/detect", dict(det[1], request_id="s7-after-switch-back"))
    bad_http, bad = c.post("/v1/models/activate", {"task": "scab", "version": "detect_scab_v99"})
    report["scenarios"]["S7"] = {"initial": start, "switched_to": other, "version_after_switch": r1["model_version"],
                                 "version_after_switch_back": r2["model_version"], "earlier_events_with_initial_version": kept,
                                 "unknown_version_http": bad_http,
                                 "pass": ok(r1["model_version"] == other and r2["model_version"] == start and kept > 0 and bad_http == 400)}

    # S9 현장 적응 주기
    report["scenarios"]["S9"] = adaptation_cycle(c)

    final = c.get("/v1/summary")
    report["final_summary"] = {k: final[k] for k in ("total", "ok_rate", "latency_ms", "flags", "counts")}
    report["checks"] = {k: v["pass"] if "pass" in v else (v["all_http_200"] and v["all_status_ok"] and v["all_fields_present"])
                        for k, v in report["scenarios"].items()}
    Path(out_path).expanduser().write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in report["checks"].items():
        print(k, "통과" if v else "실패")
    s = report["scenarios"]["S1"]
    print("S1 요청", s["requests"], "지연 ms", s["server_latency_ms"], "처리량", round(s["throughput_req_per_s"], 1), "건/초")
    return 0


def compare(a, b):
    ra = json.loads(Path(a).expanduser().read_text(encoding="utf-8"))["s1_responses"]
    rb = json.loads(Path(b).expanduser().read_text(encoding="utf-8"))["s1_responses"]
    diff = [i for i, (x, y) in enumerate(zip(ra, rb)) if x != y]
    num = 0.0
    for i in diff:  # 다른 응답에서 수치 차이의 최댓값
        for key in ("prediction", "diameter_mm", "uncertainty"):
            if isinstance(ra[i].get(key), (int, float)) and isinstance(rb[i].get(key), (int, float)):
                num = max(num, abs(ra[i][key] - rb[i][key]))
    fa, fb = (json.loads(Path(p).expanduser().read_text(encoding="utf-8"))["scenarios"]["S9"] for p in (a, b))
    same_batches = all(fa[k] == fb[k] for k in ("batch_1", "batch_2"))
    out = {"responses": len(ra), "same_length": len(ra) == len(rb), "different": len(diff), "max_numeric_difference": num,
           "first_different": [ra[i].get("request_id") for i in diff[:5]], "s9_batches_identical": same_batches,
           "pass": len(ra) == len(rb) and not diff and same_batches}
    print("S8", json.dumps(out, ensure_ascii=False))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8765")
    ap.add_argument("--out", default=str(ROOT / "service_data" / "replay.json"))
    ap.add_argument("--compare", nargs=2)
    a = ap.parse_args()
    if a.compare:
        r = compare(*a.compare)
        Path(a.compare[0]).expanduser().with_name("replay_s8.json").write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
        sys.exit(0)
    sys.exit(run(a.base, a.out))
