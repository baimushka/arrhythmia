from __future__ import annotations
import json
import logging
from pathlib import Path
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from configs.lab6_config import Lab6Config

cfg = Lab6Config()
Path(cfg.monitor_log_path).parent.mkdir(parents=True, exist_ok=True)
logging.basicConfig(filename=cfg.monitor_log_path, level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("arrhythmia_monitor")
monitor_app = FastAPI(title="Arrhythmia service monitor", version="1.0.0")
SERVICE_URL = f"http://{cfg.host}:{cfg.port}"

def fetch_service_health():
    response = httpx.get(f"{SERVICE_URL}/health", timeout=cfg.request_timeout_sec)
    response.raise_for_status()
    return response.json()

def fetch_service_metrics():
    response = httpx.get(f"{SERVICE_URL}/metrics", timeout=cfg.request_timeout_sec)
    response.raise_for_status()
    return response.json()

@monitor_app.get("/health")
def monitor_health():
    try:
        state = fetch_service_health()
        logger.info("service_state=%s active_version=%s", state["status"], state["active_version"])
        return {"monitor": "ok", "service": state}
    except httpx.HTTPError as exc:
        logger.error("service_unavailable error=%s", exc)
        raise HTTPException(status_code=503, detail=f"Основной сервис недоступен: {exc}") from exc

@monitor_app.get("/metrics")
def monitor_metrics():
    try:
        values = fetch_service_metrics()
        logger.info("metrics=%s", json.dumps(values, ensure_ascii=False))
        return values
    except httpx.HTTPError as exc:
        logger.error("metrics_unavailable error=%s", exc)
        raise HTTPException(status_code=503, detail=f"Метрики основного сервиса недоступны: {exc}") from exc

@monitor_app.get("/dashboard")
def dashboard():
    try:
        values = fetch_service_metrics()
    except httpx.HTTPError as exc:
        logger.error("dashboard_unavailable error=%s", exc)
        raise HTTPException(status_code=503, detail="Невозможно получить метрики основного сервиса") from exc
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = ["Успешные", "Ошибки", "Потерянные"]
    counts = [values["successful_requests"], values["error_requests"], values["lost_requests"]]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(labels, counts)
    ax.set_title("Состояние FastAPI-сервиса Arrhythmia")
    ax.set_ylabel("Количество запросов")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    Path(cfg.metrics_plot_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(cfg.metrics_plot_path, dpi=120)
    plt.close(fig)
    logger.info("dashboard_updated=%s", json.dumps(values, ensure_ascii=False))
    return FileResponse(cfg.metrics_plot_path, media_type="image/png", filename="monitor_metrics.png")
