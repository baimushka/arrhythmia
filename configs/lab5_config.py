from pathlib import Path
from typing import Literal
from pydantic import BaseModel, Field, model_validator

class Lab5Config(BaseModel):
    mode: Literal["similar", "random"] = "similar"
    n_samples: int = Field(default=452, gt=0, le=100_000)
    random_seed: int = Field(default=42, ge=0)
    anomaly_fraction: float = Field(default=207 / 452, ge=0.0, le=1.0)
    mean_shift: float = Field(default=0.0, ge=0.0, le=20.0)
    class_ratio_shift: float = Field(default=0.0, ge=-1.0, le=1.0)
    label_flip_fraction: float = Field(default=0.0, ge=0.0, le=1.0)
    seasonality_strength: float = Field(default=0.0, ge=0.0, le=20.0)
    output_path: Path = Path("reports/LAB5/generated.csv")
    reference_params_path: Path = Path("reports/LAB4/validator_params.npz")

    @model_validator(mode="after")
    def check_ratio(self):
        adjusted = self.anomaly_fraction + self.class_ratio_shift
        if not 0.0 <= adjusted <= 1.0:
            raise ValueError("anomaly_fraction + class_ratio_shift должна быть в диапазоне [0, 1]")
        return self
