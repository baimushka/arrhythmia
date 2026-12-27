from __future__ import annotations
import hashlib
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
import torch
from torch import nn
torch.set_num_threads(1)

class Autoencoder(nn.Module):
    def __init__(self, n_features: int, hidden_dim: int, latent_dim: int):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(n_features, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, latent_dim))
        self.decoder = nn.Sequential(nn.Linear(latent_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, n_features))

    def forward(self, x):
        return self.decoder(self.encoder(x))

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

class ModelRegistry:
    def __init__(self, model_dir: Path, registry_path: Path):
        self.model_dir = Path(model_dir)
        self.registry_path = Path(registry_path)
        self.lock = threading.RLock()
        self.models: dict[str, dict] = {}
        self.active_version: str | None = None
        self.previous_version: str | None = None
        self.history: list[dict] = []
        self._load_models()
        if not self._restore_state():
            first = "ae_full"
            self.models[first]["status"] = "рабочая"
            self.active_version = first
            self.history.append(self._event("инициализация", first, None, "исходная рабочая версия"))
            for version in self.models:
                if version != first:
                    self.models[version]["status"] = "пробная"
                    self.history.append(self._event("регистрация", version, None,
                                                     "чекпоинт загружен и прошёл проверку SHA-256; статус пробная"))
        self._write_registry()

    def _restore_state(self) -> bool:
        if not self.registry_path.is_file():
            return False
        try:
            data = json.loads(self.registry_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return False

        history = data.get("history")
        if not isinstance(history, list) or not history:
            return False

        self.history = history

        saved_versions = {v["version"]: v for v in data.get("versions", []) if "version" in v}
        for version, item in self.models.items():
            saved = saved_versions.get(version)
            if saved and saved.get("status") in {"готовится", "пробная", "рабочая", "снята"}:
                item["status"] = saved["status"]

        active = data.get("active_version")
        if active in self.models:
            self.active_version = active
        previous = data.get("previous_version")
        if previous in self.models:
            self.previous_version = previous
            
        return True

    def _load_models(self):
        manifest_path = self.model_dir / "model_manifest.json"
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
            expected_hash = manifest.get(path.name)
            actual_hash = sha256(path)
            if not expected_hash or actual_hash != expected_hash:
                raise ValueError(f"SHA-256 модели {version} не совпадает с доверенным манифестом")
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            model = Autoencoder(int(checkpoint["n_features"]), int(checkpoint["hidden_dim"]), int(checkpoint["latent_dim"]))
            model.load_state_dict(checkpoint["state_dict"])
            model.eval()
            self.models[version] = {
                "path": str(path), "sha256": actual_hash, "metrics": self._metrics_for(mode),
                "status": "готовится", "model": model,
                "median": checkpoint["median"].detach().clone().to(dtype=torch.float32),
                "mean": checkpoint["mean"].detach().clone().to(dtype=torch.float32),
                "scale": checkpoint["scale"].detach().clone().to(dtype=torch.float32),
                "threshold": float(checkpoint["threshold"]), "mode": mode,
            }
        if len(self.models) < 2:
            raise RuntimeError("Для реестра требуются две проверенные версии автоэнкодера")

    @staticmethod
    def _metrics_for(mode: str):
        if mode == "full":
            return {"pr_auc": 0.740772, "roc_auc": 0.739067, "precision_at_20": 0.75}
        return {"pr_auc": 0.735743, "roc_auc": 0.734694, "precision_at_20": 0.75}

    @staticmethod
    def _event(action, version, previous, reason):
        return {"time": datetime.now(timezone.utc).isoformat(), "action": action,
                "version": version, "previous_version": previous, "reason": reason}

    def _write_registry(self):
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        public = {"active_version": self.active_version, "previous_version": self.previous_version,
                  "versions": [{"version": version, **{k: v for k, v in item.items() if k != "model" and k not in {"median", "mean", "scale"}}}
                               for version, item in self.models.items()], "history": self.history}
        temp = self.registry_path.with_suffix(self.registry_path.suffix + ".tmp")
        temp.write_text(json.dumps(public, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temp, self.registry_path)

    def snapshot(self):
        with self.lock:
            version = self.active_version
            return version, self.models[version]

    def list_versions(self):
        with self.lock:
            return [{"version": version, **{k: v for k, v in item.items() if k != "model" and k not in {"median", "mean", "scale"}}}
                    for version, item in self.models.items()]

    def promote(self, version: str):
        with self.lock:
            if version not in self.models:
                raise KeyError(f"Версия {version} отсутствует в реестре")
            old = self.active_version
            self.models[old]["status"] = "снята"
            self.models[version]["status"] = "рабочая"
            self.previous_version = old
            self.active_version = version
            self.history.append(self._event("promote", version, old, "перевод пробной версии на 100% трафика"))
            self._write_registry()
            return old

    def rollback(self):
        with self.lock:
            target = self.previous_version
            if target is None:
                raise RuntimeError("Нет предыдущей версии для отката")
            old = self.active_version
            self.models[old]["status"] = "пробная"
            self.models[target]["status"] = "рабочая"
            self.previous_version = old
            self.active_version = target
            self.history.append(self._event("rollback", target, old, "возврат к предыдущей рабочей версии"))
            self._write_registry()
            return old

    @staticmethod
    def predict(entry: dict, features: list[float]):
        x = torch.tensor(features, dtype=torch.float32).reshape(1, -1)
        x = torch.where(torch.isfinite(x), x, entry["median"])
        x = torch.clamp((x - entry["mean"]) / entry["scale"], -10.0, 10.0)
        with torch.inference_mode():
            reconstructed = entry["model"](x)
            error = float(torch.mean((reconstructed - x) ** 2).item())
        return error, error > entry["threshold"]
