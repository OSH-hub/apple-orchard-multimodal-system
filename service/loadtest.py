"""부하 시험(S10). 설계는 docs/API_화면_설계.md 7-3절. 서버에서 실행한다(표준 라이브러리만 사용).

주소별로 동시 요청 수 1, 4, 16에서 요청을 보내고 성공률·지연·처리량을 잰다. 영상은 base64로 싣는다.
검증 분할 자료만 쓴다. 정확도 평가가 아니다.

실행: python service/loadtest.py --base http://127.0.0.1:8767 --out ~/apple_p3/service_data/loadtest.json
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay as R

LEVELS = (1, 4, 16)
COUNTS = {"detect_scab_ensemble": 40, "detect_scab_single": 80, "detect_fireblight_2class": 80, "leaf": 120, "grade": 120,
          "sensor": 120, "size": 200}
MIXED, MIXED_LEVEL = 240, 8


def post(base, path, body):
    data = json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            http, status = r.status, json.loads(r.read()).get("status")
    except urllib.error.HTTPError as e:
        http, status = e.code, "error"
    except Exception as e:  # 시간 초과·연결 실패
        http, status = 0, type(e).__name__
    return http, status, (time.perf_counter() - t0) * 1000, len(data)


def fire(base, jobs, level):
    """jobs: (주소, 본문) 목록. level 개의 스레드가 차례로 꺼내 보낸다."""
    results, lock, it = [], threading.Lock(), iter(jobs)

    def worker():
        while True:
            with lock:
                job = next(it, None)
            if job is None:
                return
            r = post(base, *job)
            with lock:
                results.append((job[0], *r))

    t0 = time.perf_counter()
    threads = [threading.Thread(target=worker) for _ in range(level)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results, time.perf_counter() - t0


def stats(results, elapsed):
    lat = sorted(r[3] for r in results)
    pct = lambda p: round(lat[min(len(lat) - 1, int(round(p * (len(lat) - 1))))], 1)
    ok = sum(r[1] == 200 and r[2] in ("ok", "degraded") for r in results)
    return {"requests": len(results), "succeeded": ok, "success_rate": ok / len(results), "latency_ms_p50": pct(0.5), "latency_ms_p95": pct(0.95),
            "latency_ms_max": round(lat[-1], 1), "throughput_req_per_s": round(len(results) / elapsed, 2),
            "mean_request_kb": round(sum(r[4] for r in results) / len(results) / 1024, 1),
            "failures": sorted({f"{r[1]}:{r[2]}" for r in results if not (r[1] == 200 and r[2] in ("ok", "degraded"))})}


def with_image(req):
    b = {k: v for k, v in req.items() if k != "image_ref"}
    b["image_b64"] = base64.b64encode((R.ROOT / req["image_ref"]).read_bytes()).decode()
    return b


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8767")
    ap.add_argument("--out", default=str(R.ROOT / "service_data" / "loadtest.json"))
    ap.add_argument("--gpu-state", default="")
    a = ap.parse_args()
    get = lambda path: json.loads(urllib.request.urlopen(a.base + path, timeout=60).read())
    activate = lambda task, v: post(a.base, "/v1/models/activate", {"task": task, "version": v})
    weather, flower = R.load_sensor()
    det = R.detect_requests()
    src = {"scab": [with_image(d) for d in det if d["task"] == "scab"], "fireblight": [with_image(d) for d in det if d["task"] == "fireblight"],
           "leaf": [with_image(d) for d in R.leaf_requests()], "grade": [with_image(d) for d in R.grade_requests()],
           "sensor": R.sensor_requests(weather, flower), "size": R.size_requests()}
    plan = {"detect_scab_ensemble": ("/v1/detect", "scab", ("scab", "detect_scab_ens5")),
            "detect_scab_single": ("/v1/detect", "scab", ("scab", "detect_scab_v2")),
            "detect_fireblight_2class": ("/v1/detect", "fireblight", ("fireblight", "detect_fireblight_v2")),
            "leaf": ("/v1/leaf/classify", "leaf", None), "grade": ("/v1/fruit/grade", "grade", None),
            "sensor": ("/v1/sensor/forecast", "sensor", None), "size": ("/v1/fruit/size", "size", None)}

    def jobs(name, n, tag):
        path, key, _ = plan[name]
        # 요청마다 request_id 를 새로 붙여 저장된 응답을 돌려받지 않게 한다(모델이 매번 돈다)
        return [(path, dict(src[key][i % len(src[key])], request_id=f"lt-{name}-{tag}-{i}")) for i in range(n)]

    report = {"base": a.base, "gpu_state_before": a.gpu_state, "levels": LEVELS, "health": get("/v1/health"), "endpoints": {}}
    # 처음 한 번은 모델을 올리는 시간이 든다. 측정 전에 주소마다 한 건씩 보내 둔다.
    for name, (_, _, act) in plan.items():
        if act:
            activate(*act)
        fire(a.base, jobs(name, 2, "warm"), 1)
    for name, (_, _, act) in plan.items():
        if act:
            activate(*act)
        report["endpoints"][name] = {"model_version": get("/v1/health")["active"].get(plan[name][2][0] if act else plan[name][1])}
        for level in LEVELS:
            s = stats(*fire(a.base, jobs(name, COUNTS[name], f"c{level}"), level))
            report["endpoints"][name][f"concurrency_{level}"] = s
            print(name, level, s, flush=True)
    activate("scab", "detect_scab_ens5")
    names = ["detect_scab_ensemble", "detect_fireblight_2class", "leaf", "grade", "sensor", "size"]
    mixed = [jobs(names[i % 6], MIXED // 6, "mix")[i // 6] for i in range(MIXED)]
    res, el = fire(a.base, mixed, MIXED_LEVEL)
    report["mixed"] = {"concurrency": MIXED_LEVEL, "composition": {n: MIXED // 6 for n in names}, **stats(res, el)}
    print("mixed", report["mixed"], flush=True)
    every = [v for e in report["endpoints"].values() for k, v in e.items() if k.startswith("concurrency_")] + [report["mixed"]]
    report["total_requests"] = sum(s["requests"] for s in every)
    report["pass"] = all(s["success_rate"] == 1.0 for s in every)
    report["summary_after"] = {k: get("/v1/summary")[k] for k in ("total", "ok_rate")}
    Path(a.out).expanduser().write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("S10", "통과" if report["pass"] else "실패", "요청", report["total_requests"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
