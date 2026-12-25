from pathlib import Path
from pydantic import BaseModel, Field


class Lab4Config(BaseModel):
    data_path: Path = Path("data/raw/arrhythmia.data")
    ml_model_path: Path = Path("reports/LAB2/ml_model.joblib")
    output_dir: Path = Path("reports/LAB4")
    chunk_size: int = Field(default=64, gt=0, le=1024)
    test_size: float = Field(default=0.2, gt=0.05, lt=0.5)
    random_seed: int = Field(default=42, ge=0)
<<<<<<< Updated upstream
    distance_quantile: float = Field(default=0.99, gt=0.5, lt=1.0)
    confidence_threshold: float = Field(default=0.55, gt=0.0, le=1.0)
    covariance_regularization: float = Field(default=1e-3, gt=0.0)
=======
    distance_quantile: float = Field(default=0.999, gt=0.5, lt=1.0)
    confidence_threshold: float = Field(default=0.55, gt=0.0, le=1.0)
    covariance_regularization: float = Field(default=1e-0, gt=0.0)
>>>>>>> Stashed changes
    shift_strength: float = Field(default=4.0, gt=0.0)
    outlier_strength: float = Field(default=12.0, gt=0.0)
    experiment_name: str = "lab4_arrhythmia_validator"
    mlflow_tracking_uri: str = "sqlite:////content/arrhythmia/mlflow.db"
