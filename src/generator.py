from __future__ import annotations
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

def _load_reference(path: str | Path):
    # чтение npz как контекстный менеджер чтобы файл закрылся сам
    with np.load(path) as params:
        mean = np.asarray(params["mean"], dtype=float)
        cov = np.asarray(params["cov"], dtype=float)
        minimum = np.asarray(params["minimum"], dtype=float)
        maximum = np.asarray(params["maximum"], dtype=float)
    # nan/inf в ковариации ломают multivariate_normal поэтому зануляем
    cov = np.nan_to_num(cov, nan=0.0, posinf=0.0, neginf=0.0)
    # симметризуем (численные погрешности могли сделать матрицу несимметричной)
    cov = (cov + cov.T) / 2
    # небольшая диагональная регуляризация нужна для положительной полуопределённости
    cov += np.eye(len(mean)) * 1e-6
    return mean, cov, minimum, maximum

def _clip_valid(x: np.ndarray, minimum: np.ndarray, maximum: np.ndarray) -> np.ndarray:
    # клипуем только признаки с невырожденным диапазоном:
    # у вырожденных min == max, и клип превратил бы гаусс в константу
    valid = np.isfinite(minimum) & np.isfinite(maximum) & ((maximum - minimum) > 1e-3)
    if valid.any():
        x[:, valid] = np.clip(x[:, valid], minimum[valid], maximum[valid])
    return x

def _psi(reference: np.ndarray, sample: np.ndarray, bins: int = 10) -> float:
    # границы бинов по квантилям референса. isfinite отсекает nan/inf
    edges = np.unique(np.quantile(reference[np.isfinite(reference)], np.linspace(0, 1, bins + 1)))
    # слишком мало уникальных границ - бины вырождены psi не считаем
    if len(edges) < 3:
        return 0.0
    # крайние бины делаем бесконечными чтобы поймать выбросы за пределами квантилей
    edges[0], edges[-1] = -np.inf, np.inf
    expected = np.histogram(reference, bins=edges)[0].astype(float)
    actual = np.histogram(sample, bins=edges)[0].astype(float)
    # нормируем в доли и клипуем снизу (чтобы log не ушёл в -inf при пустом бине)
    expected = np.clip(expected / max(expected.sum(), 1), 1e-6, None)
    actual = np.clip(actual / max(actual.sum(), 1), 1e-6, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))

def generate(config, reference_params_path: str | Path | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(config.random_seed)
    n_features = 279
    if config.mode == "similar":
        params_path = reference_params_path or config.reference_params_path
        mean, cov, minimum, maximum = _load_reference(params_path)
        # размерность берём из референса, а не из константы 279
        n_features = len(mean)
        # method="eigh" устойчивее к почти-вырожденным ковариациям, чем svd
        x = rng.multivariate_normal(mean, cov, size=config.n_samples, method="eigh")
        # обрезаем в наблюдаемые границы, но только там, где диапазон не вырожден
        x = _clip_valid(x, minimum, maximum)
    else:
        params_path = reference_params_path or config.reference_params_path
        mean, cov, minimum, maximum = _load_reference(params_path)
        n_features = len(mean)
        # если границы не заданы (nan/inf) строим их сами как mean +- 3 sigma
        low = np.where(np.isfinite(minimum), minimum, mean - 3 * np.sqrt(np.diag(cov)))
        high = np.where(np.isfinite(maximum), maximum, mean + 3 * np.sqrt(np.diag(cov)))
        # у вырожденных признаков low == high: расширяем до mean +- 3 sigma
        degenerate = (high - low) <= 1e-3
        low = np.where(degenerate, mean - 3 * np.sqrt(np.diag(cov)), low)
        high = np.where(degenerate, mean + 3 * np.sqrt(np.diag(cov)), high)
        x = rng.uniform(low, high, size=(config.n_samples, n_features))

    # сдвиг доли классов суммируем с базовой долей и клипуем в [0, 1]
    anomaly_fraction = float(np.clip(config.anomaly_fraction + config.class_ratio_shift, 0, 1))
    n_anomaly = int(round(config.n_samples * anomaly_fraction))
    flags = np.zeros(config.n_samples, dtype=np.int8)
    if n_anomaly:
        # replace=False чтобы не выбрать один и тот же индекс дважды
        anomaly_idx = rng.choice(config.n_samples, size=n_anomaly, replace=False)
        flags[anomaly_idx] = 1
        # масштаб по std признаков, чтобы шум был сопоставим с разбросом данных
        scale = np.maximum(np.nanstd(x, axis=0), 1.0)
        # аномалии = сдвиг на 4 сигмы (шум), а не замена значений
        x[anomaly_idx] += rng.normal(0, 4.0, size=(n_anomaly, n_features)) * scale

    if config.mean_shift:
        # сдвигаем каждый признак на mean_shift его же сигм
        x += config.mean_shift * np.maximum(np.nanstd(x, axis=0), 1.0)
    if config.seasonality_strength:
        # синусоида по номеру строки, добавляем только в первый признак
        phase = np.sin(np.linspace(0, 2 * np.pi, config.n_samples, endpoint=False))
        x[:, 0] += config.seasonality_strength * phase
    if config.label_flip_fraction:
        count = int(round(config.n_samples * config.label_flip_fraction))
        flip_idx = rng.choice(config.n_samples, size=count, replace=False)
        # инвертируем метку: 0 -> 1, 1 -> 0
        flags[flip_idx] = 1 - flags[flip_idx]

    columns = [f"feature_{i:03d}" for i in range(n_features)]
    result = pd.DataFrame(x, columns=columns)
    result["is_anomaly"] = flags
    return result

def compare_to_reference(sample: pd.DataFrame, reference_params_path: str | Path) -> pd.DataFrame:
    mean, cov, minimum, maximum = _load_reference(reference_params_path)
    # фиксированный seed (чтобы сравнение было воспроизводимым между запусками)
    rng = np.random.default_rng(2026)
    # референс не короче сэмпла и не меньше 1000 точек, иначе ks/psi шумные
    reference = rng.multivariate_normal(mean, cov, size=max(len(sample), 1000), method="eigh")
    # клипуем референс теми же правилами, что и generate, иначе сравнение нечестное
    reference = _clip_valid(reference, minimum, maximum)
    rows = []
    # только признаки, служебные колонки (is_anomaly) в сравнение не берём
    feature_cols = [c for c in sample.columns if c.startswith("feature_")]
    for i, col in enumerate(feature_cols):
        ref = reference[:, i]
        generated = sample[col].to_numpy(dtype=float)
        rows.append({
            "feature": col,
            "mean_reference": float(np.mean(ref)),
            "mean_generated": float(np.mean(generated)),
            "psi": _psi(ref, generated),
            # ks_2samp возвращает статистику и p-value, берём только статистику
            "ks": float(ks_2samp(ref, generated).statistic),
            "reference_source": "LAB4 validator_params.npz Gaussian summary (proxy; raw UCI file absent)",
        })
    return pd.DataFrame(rows)

def dataframe_sha256(frame: pd.DataFrame) -> str:
    # хэшируем csv-представление с фиксированной точностью
    payload = frame.to_csv(index=False, float_format="%.10g").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()

def save_generation(config, output_path: str | Path | None = None) -> tuple[pd.DataFrame, str]:
    frame = generate(config)
    path = Path(output_path or config.output_path)
    # создаём родительские папки, если reports/LAB5 ещё нет
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, float_format="%.10g")
    # возвращаем и датафрейм, и хэш
    return frame, dataframe_sha256(frame)
