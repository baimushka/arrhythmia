from __future__ import annotations
import logging
import threading
import time
from collections import deque
from pathlib import Path
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from joblib import Parallel, delayed
import os
from configs.lab6_config import Lab6Config
from services.model_registry import ModelRegistry
from services.schemas import (PredictRequest, PredictResponse, VersionRequest,
                               HealthResponse, PromoteResponse, RollbackResponse,
                               MetricsResponse, ModelsResponse, PredictBatchRequest, PredictBatchResponse)

cfg = Lab6Config()
Path(cfg.log_path).parent.mkdir(parents=True, exist_ok=True)
logging.basicConfig(filename=cfg.log_path, level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("arrhythmia_api")
registry = ModelRegistry(cfg.model_dir, cfg.registry_path)
state_lock = threading.Lock()
stats = {"requests": 0, "successful": 0, "errors": 0, "lost": 0, "latencies_ms": deque(maxlen=10000),
         "last_request_time": None}
app = FastAPI(title="Arrhythmia anomaly service", version="1.0.0")
BATCH_N_JOBS = min(2, os.cpu_count() or 1)

@app.middleware("http")
async def collect_metrics(request: Request, call_next):
    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        with state_lock:
            stats["requests"] += 1
            stats["errors"] += 1
        logger.exception("request_failed path=%s", request.url.path)
        raise
    elapsed = (time.perf_counter() - started) * 1000
    with state_lock:
        stats["requests"] += 1
        stats["latencies_ms"].append(elapsed)
        stats["last_request_time"] = time.time()
        if response.status_code < 400:
            stats["successful"] += 1
        else:
            stats["errors"] += 1
    return response

@app.get("/health", response_model=HealthResponse)
def health():
    version, _ = registry.snapshot()
    return {"status": "ok", "active_version": version}

@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest):
    version, entry = registry.snapshot()
    error, anomaly = registry.predict(entry, payload.features)
    logger.info("prediction version=%s anomaly=%s reconstruction_error=%.8f", version, anomaly, error)
    return PredictResponse(version=version, prediction=int(anomaly), is_anomaly=anomaly,
                           reconstruction_error=error, threshold=entry["threshold"], model_sha256=entry["sha256"])

def _predict_one(features: list[float]):
    version, entry = registry.snapshot()
    error, anomaly = registry.predict(entry, features)
    return PredictResponse(version=version, prediction=int(anomaly), is_anomaly=anomaly,
                           reconstruction_error=error, threshold=entry["threshold"], model_sha256=entry["sha256"])

@app.post("/predict/batch", response_model=PredictBatchResponse)
def predict_batch(payload: PredictBatchRequest):
    n_jobs = min(BATCH_N_JOBS, os.cpu_count() or 1, len(payload.items))
    feature_rows = [item.features for item in payload.items]
    try:
        results = Parallel(n_jobs=n_jobs, prefer="threads")(
            delayed(_predict_one)(features) for features in feature_rows
        )
    except Exception as exc:
        # Отказ одного исполнителя не останавливает API: пакет повторяется последовательно.
        logger.exception("batch_parallel_failed fallback=sequential")
        try:
            results = [_predict_one(features) for features in feature_rows]
        except Exception as fallback_exc:
            raise HTTPException(status_code=503, detail=f"Пакетная обработка не выполнена: {fallback_exc}") from fallback_exc
    return PredictBatchResponse(predictions=results, count=len(results), n_jobs=n_jobs)

@app.get("/metrics", response_model=MetricsResponse)
def metrics():
    with state_lock:
        values = list(stats["latencies_ms"])
        result = {"requests_total": stats["requests"], "successful_requests": stats["successful"],
                  "error_requests": stats["errors"], "lost_requests": stats["lost"],
                  "success_rate": stats["successful"] / stats["requests"] if stats["requests"] else 1.0,
                  "last_request_time": stats["last_request_time"]}
    if values:
        import numpy as np
        result.update({"latency_p50_ms": float(np.percentile(values, 50)),
                       "latency_p95_ms": float(np.percentile(values, 95)),
                       "latency_p99_ms": float(np.percentile(values, 99))})
    else:
        result.update({"latency_p50_ms": 0.0, "latency_p95_ms": 0.0, "latency_p99_ms": 0.0})
    return result

@app.get("/models", response_model=ModelsResponse)
def models():
    return {"active_version": registry.active_version, "versions": registry.list_versions(), "history": registry.history}

@app.post("/promote", response_model=PromoteResponse)
def promote(payload: VersionRequest):
    try:
        previous = registry.promote(payload.version)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    logger.info("promote version=%s previous=%s traffic_percent=100", payload.version, previous)
    return PromoteResponse(active_version=payload.version, previous_version=previous,
                           traffic_percent=100.0, status="рабочая")

@app.post("/rollback", response_model=RollbackResponse)
def rollback():
    try:
        rolled_from = registry.rollback()
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    logger.info("rollback active=%s rolled_back_from=%s", registry.active_version, rolled_from)
    return RollbackResponse(active_version=registry.active_version, rolled_back_from=rolled_from, status="рабочая")

@app.exception_handler(404)
async def not_found(request: Request, exc):
    return JSONResponse(status_code=404, content={"detail": "Адрес не найден"})
