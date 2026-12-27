from __future__ import annotations
import json, sys, time, statistics
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from configs.lab5_config import Lab5Config
from configs.lab7_config import Lab7Config
from src.generator import generate
from services import api
from services.drift_monitor import FEATURES, window_metrics, build_evidently_report

def main():
    cfg = Lab7Config()
    out = cfg.output_dir
    out.mkdir(parents=True, exist_ok=True)
    ref_cfg = Lab5Config(mode="similar", n_samples=max(1000, cfg.window_size * 10), random_seed=cfg.random_seed,
                         anomaly_fraction=0.0, mean_shift=0.0)
    reference_raw = generate(ref_cfg)
    client = TestClient(api.app)
    items = [{"features": row} for row in reference_raw[FEATURES].to_numpy(dtype=float).tolist()]
    # Прогрев пакетного API.
    for _ in range(cfg.benchmark_warmup):
        response = client.post("/predict/batch", json={"items": items[:cfg.batch_size]})
        response.raise_for_status()
    benchmark = []
    for workers in sorted(set([1, min(cfg.n_jobs, __import__("os").cpu_count() or 1)])):
        api.BATCH_N_JOBS = workers
        for repeat in range(cfg.benchmark_repeats):
            started = time.perf_counter()
            response = client.post("/predict/batch", json={"items": items})
            elapsed = time.perf_counter() - started
            response.raise_for_status()
            n = response.json()["count"]
            benchmark.append({"executors": workers, "repeat": repeat + 1,
                              "requests": n, "latency_total_sec": elapsed,
                              "latency_per_request_ms": elapsed * 1000 / n,
                              "throughput_rps": n / elapsed})
    pd.DataFrame(benchmark).to_csv(out / "parallel_benchmark.csv", index=False)
    bench = pd.DataFrame(benchmark)
    summary = bench.groupby("executors").agg(
        latency_mean_ms=("latency_per_request_ms","mean"),
        latency_p95_ms=("latency_per_request_ms", lambda x: float(np.percentile(x,95))),
        throughput_mean_rps=("throughput_rps","mean"),
        repeats=("repeat","count")).reset_index()
    # Получаем эталонные ошибки реконструкции и предсказания.
    def score(frame):
        scores=[]
        for row in frame[FEATURES].to_numpy(dtype=float):
            result=client.post("/predict",json={"features":row.tolist()}).json()
            scores.append((result["reconstruction_error"],result["prediction"]))
        scored=frame.copy()
        scored["reconstruction_error"]=[x[0] for x in scores]
        scored["prediction"]=[x[1] for x in scores]
        return scored
    reference=score(reference_raw)
    scenarios = [
        ("clean", Lab5Config(mode="similar", n_samples=cfg.window_size*5, random_seed=cfg.random_seed+1,
                             anomaly_fraction=0.0, mean_shift=0.0)),
        ("mean_shift", Lab5Config(mode="similar", n_samples=cfg.window_size*5, random_seed=cfg.random_seed+2,
                                  anomaly_fraction=0.0, mean_shift=2.0)),
        ("class_ratio_shift", Lab5Config(mode="similar", n_samples=cfg.window_size*5, random_seed=cfg.random_seed+3,
                                         anomaly_fraction=0.0, class_ratio_shift=0.5)),
    ]
    drift_rows=[]
    drill_rows=[]
    false_alerts=0
    for scenario, gen_cfg in scenarios:
        stream=score(generate(gen_cfg))
        detected_window=None
        for start in range(0, len(stream)-cfg.window_size+1, cfg.window_step):
            window=stream.iloc[start:start+cfg.window_size]
            values=window_metrics(reference,window)
            alert=(values["feature_psi_mean"] >= cfg.drift_threshold or
                   values["reconstruction_error_psi"] >= cfg.drift_threshold or
                   values["prediction_psi"] >= cfg.drift_threshold)
            row={"scenario":scenario,"window_start":start,"window_end":start+len(window),
                 "alert":bool(alert),**values}
            drift_rows.append(row)
            if alert and detected_window is None:
                detected_window=start//cfg.window_step+1
        if scenario=="clean":
            false_alerts=sum(1 for r in drift_rows if r["scenario"]=="clean" and r["alert"])
        expected="NO_ALERT" if scenario=="clean" else "DRIFT"
        actual="NO_ALERT" if detected_window is None else "DRIFT"
        drill_rows.append({"scenario":scenario,"expected":expected,"actual":actual,
                           "detected_window":detected_window,
                           "detection_delay_rows":None if detected_window is None else (detected_window-1)*cfg.window_step,
                           "threshold":cfg.drift_threshold,"passed":actual==expected})
        if scenario=="clean":
            html_meta=build_evidently_report(reference,stream,out/"evidently_report.html")
    pd.DataFrame(drift_rows).to_csv(out/"drift_metrics.csv",index=False)
    pd.DataFrame(drill_rows).to_csv(out/"drift_drills.csv",index=False)
    report_meta={"evidently":html_meta,"window_size":cfg.window_size,"window_step":cfg.window_step,
                 "threshold":cfg.drift_threshold,"false_alerts_clean":false_alerts,
                 "benchmark_summary":summary.to_dict(orient="records")}
    (out/"evidently_report_status.json").write_text(json.dumps(report_meta,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report_meta,ensure_ascii=False,indent=2))
if __name__=="__main__":
    main()
