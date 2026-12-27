from pathlib import Path
from pydantic import BaseModel, Field

class Lab6Config(BaseModel):
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    monitor_host: str = "127.0.0.1"
    monitor_port: int = Field(default=8001, ge=1, le=65535)
    feature_count: int = Field(default=279, gt=0)
    model_dir: Path = Path("reports/LAB6/models")
    registry_path: Path = Path("reports/LAB6/registry.json")
    log_path: Path = Path("reports/LAB6/service.log")
    monitor_log_path: Path = Path("reports/LAB6/monitor.log")
    metrics_plot_path: Path = Path("reports/LAB6/monitor_metrics.png")
    request_timeout_sec: float = Field(default=10.0, gt=0)
