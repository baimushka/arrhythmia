from pathlib import Path
from pydantic import BaseModel, Field

class Lab7Config(BaseModel):
    n_jobs: int = Field(default=2, ge=1, le=(__import__("os").cpu_count() or 1))
    batch_size: int = Field(default=32, gt=0, le=10000)
    benchmark_warmup: int = Field(default=2, ge=1)
    benchmark_repeats: int = Field(default=5, ge=2)
    window_size: int = Field(default=100, ge=20)
    window_step: int = Field(default=50, ge=1)
    drift_threshold: float = Field(default=0.30, gt=0)
    reference_params_path: Path = Path("reports/LAB4/validator_params.npz")
    output_dir: Path = Path("reports/LAB7")
    random_seed: int = Field(default=42, ge=0)
