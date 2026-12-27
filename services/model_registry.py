from __future__ import annotations
import hashlib
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
import torch
from torch import nn

# ограничиваем вычисления одним потоком, чтобы предсказание было детерминированным
torch.set_num_threads(1)

class Autoencoder(nn.Module):
    def __init__(self, n_features: int, hidden_dim: int, latent_dim: int):
        super().__init__()
        # энкодер сжимает признаки до латентного вектора
        self.encoder = nn.Sequential(
            nn.Linear(n_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        # декодер восстанавливает исходную размерность
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_features),
        )

    def forward(self, x):
        # возвращаем реконструкцию, а не латентное представление: аномалия определяется по ошибке восстановления
        return self.decoder(self.encoder(x))


def sha256(path: Path) -> str:
    # читаем файл блоками по 1 мб
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class ModelRegistry:
    def __init__(self, model_dir: Path, registry_path: Path):
        self.model_dir = Path(model_dir)
        self.registry_path = Path(registry_path)
        # rlock - реентерабельная блокировка
        self.lock = threading.RLock()
        self.models: dict[str, dict] = {}
        self.active_version: str | None = None
        self.previous_version: str | None = None
        self.history: list[dict] = []
        self._load_models()
        # фиксируем начальное состояние реестра на диске
        self._write_registry()

    def _load_models(self):
        manifest_path = self.model_dir / "model_manifest.json"
        # без манифеста хешей доверять чекпоинтам нельзя
        if not manifest_path.is_file():
            raise RuntimeError("Отсутствует манифест хешей моделей")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        candidates = [
            ("ae_full", self.model_dir / "autoencoder_full.pt", "full"),
            ("ae_chunk", self.model_dir / "autoencoder_chunk.pt", "chunk"),
        ]
        for version, path, mode in candidates:
            if not path.is_file():
                continue
            # expected_hash из манифеста, actual_hash считаем по файлу
            expected_hash = manifest.get(path.name)
            actual_hash = sha256(path)
            if not expected_hash or actual_hash != expected_hash:
                raise ValueError(
                    f"SHA-256 модели {version} не совпадает с доверенным манифестом"
                )
            # weights_only=True - безопасная загрузка только тензоров
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            model = Autoencoder(
                int(checkpoint["n_features"]),
                int(checkpoint["hidden_dim"]),
                int(checkpoint["latent_dim"]),
            )
            model.load_state_dict(checkpoint["state_dict"])
            # переводим слои в режим инференса
            model.eval()
            self.models[version] = {
                "path": str(path),
                "sha256": actual_hash,
                "metrics": self._metrics_for(mode),
                "status": "готовится",
                "model": model,
                # detach отрывает от графа, clone избегает разделяемой памяти
                "median": checkpoint["median"].detach().clone().to(dtype=torch.float32),
                "mean": checkpoint["mean"].detach().clone().to(dtype=torch.float32),
                "scale": checkpoint["scale"].detach().clone().to(dtype=torch.float32),
                "threshold": float(checkpoint["threshold"]),
                "mode": mode,
            }
        # реестр требует обе версии
        if len(self.models) < 2:
            raise RuntimeError("Для реестра требуются две проверенные версии автоэнкодера")
        # первая версия сразу рабочая, остальные - пробные
        first = "ae_full"
        self.models[first]["status"] = "рабочая"
        self.active_version = first
        self.history.append(self._event("инициализация", first, None, "исходная рабочая версия"))
        for version in self.models:
            if version != first:
                self.models[version]["status"] = "пробная"
                self.history.append(
                    self._event(
                        "регистрация",
                        version,
                        None,
                        "чекпоинт загружен и прошёл проверку SHA-256; статус пробная",
                    )
                )

    @staticmethod
    def _metrics_for(mode: str):
        # значения взяты из отчёта лр3
        if mode == "full":
            return {"pr_auc": 0.740772, "roc_auc": 0.739067, "precision_at_20": 0.75}
        return {"pr_auc": 0.735743, "roc_auc": 0.734694, "precision_at_20": 0.75}

    @staticmethod
    def _event(action, version, previous, reason):
        # время в utc, чтобы история не зависела от часового пояса сервера
        return {
            "time": datetime.now(timezone.utc).isoformat(),
            "action": action,
            "version": version,
            "previous_version": previous,
            "reason": reason,
        }

    def _write_registry(self):
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        # из публичного json исключаем объект модели и тензоры нормализации, которые не сериализуются в json
        public = {
            "active_version": self.active_version,
            "previous_version": self.previous_version,
            "versions": [
                {
                    "version": version,
                    **{
                        k: v
                        for k, v in item.items()
                        if k != "model" and k not in {"median", "mean", "scale"}
                    },
                }
                for version, item in self.models.items()
            ],
            "history": self.history,
        }
        # запись во временный файл + os.replace - атомарная замена
        temp = self.registry_path.with_suffix(self.registry_path.suffix + ".tmp")
        temp.write_text(json.dumps(public, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temp, self.registry_path)

    def snapshot(self):
        # возвращаем пару (version, entry) под блокировкой, чтобы активная версия
        with self.lock:
            version = self.active_version
            return version, self.models[version]

    def list_versions(self):
        with self.lock:
            return [
                {
                    "version": version,
                    **{
                        k: v
                        for k, v in item.items()
                        if k != "model" and k not in {"median", "mean", "scale"}
                    },
                }
                for version, item in self.models.items()
            ]

    def promote(self, version: str):
        with self.lock:
            if version not in self.models:
                raise KeyError(f"Версия {version} отсутствует в реестре")
            old = self.active_version
            # старая активная версия помечается снятой, новая - рабочей
            self.models[old]["status"] = "снята"
            self.models[version]["status"] = "рабочая"
            self.previous_version = old
            self.active_version = version
            self.history.append(
                self._event("promote", version, old, "перевод пробной версии на 100% трафика")
            )
            self._write_registry()
            return old

    def rollback(self):
        with self.lock:
            target = self.previous_version
            if target is None:
                raise RuntimeError("Нет предыдущей версии для отката")
            old = self.active_version
            # меняем статусы местами (текущая становится пробной, целевая - рабочей)
            self.models[old]["status"] = "пробная"
            self.models[target]["status"] = "рабочая"
            # после отката предыдущей становится та, с которой откатились
            self.previous_version = old
            self.active_version = target
            self.history.append(
                self._event("rollback", target, old, "возврат к предыдущей рабочей версии")
            )
            self._write_registry()
            return old

    @staticmethod
    def predict(entry: dict, features: list[float]):
        x = torch.tensor(features, dtype=torch.float32).reshape(1, -1)
        # нечисловые значения (nan/inf) заменяем медианой обучающей выборки
        x = torch.where(torch.isfinite(x), x, entry["median"])
        # стандартизация и обрезка выбросов до +-10 сигм
        x = torch.clamp((x - entry["mean"]) / entry["scale"], -10.0, 10.0)
        # inference_mode отключает построение графа вычислений
        with torch.inference_mode():
            reconstructed = entry["model"](x)
            # ошибка средний квадрат разности реконструкции и входа
            error = float(torch.mean((reconstructed - x) ** 2).item())
        # аномалия, если ошибка превышает порог threshold
        return error, error > entry["threshold"]
