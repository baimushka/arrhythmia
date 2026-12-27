from math import isfinite
from pydantic import BaseModel, ConfigDict, Field, field_validator

FEATURE_COUNT = 279

class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    features: list[float] = Field(min_length=FEATURE_COUNT, max_length=FEATURE_COUNT)

    @field_validator("features")
    @classmethod
    def validate_features(cls, values):
        if len(values) != FEATURE_COUNT:
            raise ValueError(f"Ожидается ровно {FEATURE_COUNT} признаков Arrhythmia")
        if any(not isfinite(value) for value in values):
            raise ValueError("Все признаки должны быть конечными числами")
        if any(abs(value) > 3.4028235e38 for value in values):
            raise ValueError("Значение признака выходит за диапазон представления float32")
        return values

class PredictResponse(BaseModel):
    version: str
    prediction: int = Field(ge=0, le=1, description="0 — норма, 1 — аномалия")
    is_anomaly: bool
    reconstruction_error: float
    threshold: float
    model_sha256: str

class VersionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: str = Field(min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9_.-]+$")

class HealthResponse(BaseModel):
    status: str
    active_version: str

class PromoteResponse(BaseModel):
    active_version: str
    previous_version: str | None
    traffic_percent: float
    status: str

class RollbackResponse(BaseModel):
    active_version: str
    rolled_back_from: str
    status: str

class MetricsResponse(BaseModel):
    requests_total: int
    successful_requests: int
    error_requests: int
    lost_requests: int
    success_rate: float
    last_request_time: float | None
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float

class ModelVersionResponse(BaseModel):
    version: str
    path: str
    sha256: str
    metrics: dict[str, float]
    status: str
    mode: str

class ModelsResponse(BaseModel):
    active_version: str
    versions: list[ModelVersionResponse]
    history: list[dict]


class PredictBatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    items: list[PredictRequest] = Field(min_length=1, max_length=10000)

class PredictBatchResponse(BaseModel):
    predictions: list[PredictResponse]
    count: int
    n_jobs: int
