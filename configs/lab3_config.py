from pathlib import Path  # работа с путями к файлам
from typing import Literal  # тип "одно из фиксированных значений"
from pydantic import BaseModel, Field, model_validator  # валидация конфига

class Lab3Config(BaseModel):  # модель конфигурации эксперимента Lab3
    data_path: Path = Path("data/raw/arrhythmia.data")  # путь к датасету
    loading_mode: Literal["full", "chunk", "both"] = "both"  # режим загрузки данных
    output_dir: Path = Path("reports/LAB3")  # папка для отчётов
    chunk_size: int = Field(default=64, gt=0, le=1024)  # размер чанка (1..1024)
    batch_size: int = Field(default=32, gt=0, le=512)  # размер батча (1..512)
    epochs: int = Field(default=100, ge=1, le=500)  # число эпох (1..500)
    patience: int = Field(default=12, ge=1, le=100)  # терпение early stopping
    min_delta: float = Field(default=1e-5, ge=0)  # минимальное улучшение метрики
    learning_rate: float = Field(default=1e-3, gt=0, le=0.1)  # скорость обучения
    latent_dim: int = Field(default=32, ge=2, le=256)  # размерность латентного слоя
    hidden_dim: int = Field(default=64, ge=8, le=512)  # размер скрытого слоя
    test_size: float = Field(default=0.2, gt=0, lt=0.5)  # доля тестовой выборки
    validation_size: float = Field(default=0.2, gt=0, lt=0.5)  # доля валидационной выборки
    threshold_quantile: float = Field(default=0.95, gt=0.5, lt=1)  # квантиль для порога аномалий
    precision_k: int = Field(default=20, ge=1)  # k для precision@k
    bootstrap_samples: int = Field(default=500, ge=100)  # число bootstrap-выборок
    random_seed: int = Field(default=42, ge=0)  # сид для основных случайностей
    bootstrap_seed: int = Field(default=42, ge=0)  # сид для bootstrap
    num_workers: int = Field(default=0, ge=0, le=8)  # число воркеров DataLoader
    device: str = "auto"  # устройство: auto/cpu/cuda
    deterministic: bool = True  # детерминированный режим
    experiment_name: str = "lab3_arrhythmia"  # имя эксперимента
    mlflow_tracking_uri: str = "sqlite:///mlflow.db"  # URI для MLflow

    @model_validator(mode="after")  # валидатор после создания модели
    def check_paths_and_device(self):  # проверка корректности device
        if self.device not in {"auto", "cpu", "cuda"}:  # допустимые значения device
            raise ValueError("device должен быть auto, cpu или cuda")  # ошибка при неверном значении
        return self  # вернуть валидированный объект
