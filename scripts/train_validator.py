from __future__ import annotations
import argparse
import hashlib
import json
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import psutil
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from configs.lab4_config import Lab4Config


def sha256(path: Path) -> str:
    # sha256 файла блоками по 1 мб
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_labels(path: Path, chunk_size: int) -> np.ndarray:
    # читаем только последний столбец (метки) чанками и превращаем в бинарный вектор
    parts = []
    for frame in pd.read_csv(path, header=None, na_values="?", chunksize=chunk_size):
        # последний столбец целевая метка. всё, что не число, становится nan
        labels = pd.to_numeric(frame.iloc[:, -1], errors="coerce")
        if labels.isna().any():
            raise ValueError("В последнем столбце обнаружены отсутствующие метки")
        # класс 1 норма, остальные аномалия. получаем 0 для нормы и 1 для аномалии
        parts.append((labels.to_numpy(dtype=int) != 1).astype(np.int8))
    y = np.concatenate(parts)
    if len(y) != 452 or not np.isin(y, [0, 1]).all():
        raise ValueError(f"Ожидалось 452 строки Arrhythmia, получено {len(y)}")
    return y


def raw_chunks(path: Path, chunk_size: int):
    # генератор, который отдаёт сырые признаки чанками вместе с глобальным смещением offset
    offset = 0
    for frame in pd.read_csv(path, header=None, na_values="?", chunksize=chunk_size):
        # берём все столбцы кроме признаков, приводим к числу и к float64
        x = frame.iloc[:, :-1].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        # любые бесконечности превращаем в nan, чтобы импутер мог их обработать
        x[~np.isfinite(x)] = np.nan
        yield offset, x
        offset += len(x)


def transformed(x: np.ndarray, preprocess: dict) -> np.ndarray:
    # предобработка берётся из модели ЛР2
    # сначала заполняем пропуски импутером, затем масштабируем скалером
    x = preprocess["imputer"].transform(x)
    x = preprocess["scaler"].transform(x)
    x = np.asarray(x, dtype=np.float64)
    # после преобразований на всякий случай зануляем всё нечисловое
    x[~np.isfinite(x)] = 0.0
    return x


def fit_stats_full(path: Path, selected: np.ndarray, chunk_size: int, preprocess: dict, reg: float):
    # полный режим: собираем все выбранные нормальные строки в один массив и считаем статистики целиком
    blocks = []
    selected_set = set(map(int, selected))
    for offset, x in raw_chunks(path, chunk_size):
        # переводим глобальные индексы в локальные внутри текущего чанка
        ids = [i - offset for i in selected_set if offset <= i < offset + len(x)]
        if ids:
            blocks.append(transformed(x[ids], preprocess))
    data = np.concatenate(blocks, axis=0)
    return stats_from_matrix(data, reg)


def stats_from_matrix(data: np.ndarray, reg: float) -> dict:
    # среднее и ковариация по уже собранной матрице нормальных объектов
    mean = data.mean(axis=0)
    centered = data - mean
    # выборочная ковариация (делим на n-1, но защищаемся от n=1)
    cov = centered.T @ centered / max(len(data) - 1, 1)
    # добавляем регуляризацию к диагонали, чтобы матрица была обратимой
    cov += np.eye(cov.shape[0]) * reg
    # псевдообратная матрица - устойчивее к вырожденности, чем обычная inverse
    inv_cov = np.linalg.pinv(cov, hermitian=True)
    return {"mean": mean, "cov": cov, "inv_cov": inv_cov,
            "minimum": data.min(axis=0), "maximum": data.max(axis=0),
            "n_train_normal": np.asarray(len(data), dtype=np.int64)}


def fit_stats_chunk(path: Path, selected: np.ndarray, chunk_size: int, preprocess: dict, reg: float) -> dict:
    # чанковый режим: считаем статистики за один проход, не храня все строки в памяти
    selected_set = set(map(int, selected))
    n = 0
    sum_x = sum_xx = min_x = max_x = None
    # однопроходные суммы и суммы внешних произведений (память не зависит от числа строк)
    for offset, x in raw_chunks(path, chunk_size):
        ids = [i - offset for i in selected_set if offset <= i < offset + len(x)]
        if not ids:
            continue
        z = transformed(x[ids], preprocess)
        if sum_x is None:
            # инициализируем аккумуляторы по размерности признаков при первом непустом чанке
            d = z.shape[1]
            sum_x = np.zeros(d, dtype=np.float64)
            sum_xx = np.zeros((d, d), dtype=np.float64)
            min_x = np.full(d, np.inf)
            max_x = np.full(d, -np.inf)
        # накапливаем сумму, сумму квадратов и покоординатные мин/макс
        sum_x += z.sum(axis=0)
        sum_xx += z.T @ z
        min_x = np.minimum(min_x, z.min(axis=0))
        max_x = np.maximum(max_x, z.max(axis=0))
        n += len(z)
    if n < 2:
        raise ValueError("Недостаточно нормальных объектов для оценки ковариации")
    mean = sum_x / n
    # восстанавливаем ковариацию из суммы квадратов и среднего по формуле
    cov = (sum_xx - n * np.outer(mean, mean)) / (n - 1)
    cov += np.eye(len(mean)) * reg
    return {"mean": mean, "cov": cov, "inv_cov": np.linalg.pinv(cov, hermitian=True),
            "minimum": min_x, "maximum": max_x,
            "n_train_normal": np.asarray(n, dtype=np.int64)}


def mahalanobis(x: np.ndarray, stats: dict) -> np.ndarray:
    # расстояние Махаланобиса для каждого объекта: sqrt((x-mu)^T inv_cov (x-mu))
    delta = x - stats["mean"]
    # einsum считает квадратичную форму сразу для всех строк без явного цикла
    d2 = np.einsum("ij,jk,ik->i", delta, stats["inv_cov"], delta, optimize=True)
    return np.sqrt(np.maximum(d2, 0.0))


def validator_score(x: np.ndarray, probability: np.ndarray, supplied_prediction: np.ndarray,
                    stats: dict, distance_limit: float, confidence_limit: float):
    # считаем расстояние, уверенность модели и её собственный прогноз
    distance = mahalanobis(x, stats)
    confidence = np.max(probability, axis=1)
    model_prediction = np.argmax(probability, axis=1)
    # если переданный прогноз не совпадает с прогнозом модели это тоже повод отклонить
    inconsistent = supplied_prediction != model_prediction
    reject = (distance > distance_limit) | (confidence < confidence_limit) | inconsistent
    # нормируем расстояние и уверенность, берём максимум как итоговый скор подозрительности
    score = np.maximum(distance / max(distance_limit, 1e-12),
                       confidence_limit / np.maximum(confidence, 1e-12))
    score[inconsistent] = np.maximum(score[inconsistent], 10.0)
    return reject.astype(np.int8), score, distance, confidence


def metrics_for(y_true, rejected, score):
    # считаем precision/recall отклонений долю ложных отказов и ROC-AUC
    return {
        "rejection_precision": float(precision_score(y_true, rejected, zero_division=0)),
        "rejection_recall": float(recall_score(y_true, rejected, zero_division=0)),
        "false_rejection_rate": float(np.mean(rejected[y_true == 0])) if np.any(y_true == 0) else float("nan"),
        "roc_auc": float(roc_auc_score(y_true, score)) if len(np.unique(y_true)) == 2 else float("nan"),
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["full", "chunk", "both"], default="both")
    args = parser.parse_args()
    cfg = Lab4Config()
    if not cfg.data_path.exists():
        raise FileNotFoundError(f"Не найден датасет: {cfg.data_path}. Поместите arrhythmia.data в data/raw/")
    if not cfg.ml_model_path.exists():
        raise FileNotFoundError(f"Не найдена рабочая ML-модель ЛР2: {cfg.ml_model_path}")

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    y = read_labels(cfg.data_path, cfg.chunk_size)
    idx = np.arange(len(y))
    # стратифицированное разбиение на train/test с фиксированным seed
    train_idx, test_idx = train_test_split(idx, test_size=cfg.test_size,
                                           random_state=cfg.random_seed, stratify=y)
    # для оценки нормального распределения берём только нормальные объекты из train
    train_normal_idx = train_idx[y[train_idx] == 0]
    if len(train_normal_idx) < 3:
        raise ValueError("В обучающей части недостаточно объектов нормального класса")

    bundle = joblib.load(cfg.ml_model_path)
    model = bundle["model"]
    preprocess = {"imputer": bundle["imputer"], "scaler": bundle["scaler"]}
    test_raw_parts = []
    selected_test = set(map(int, test_idx))
    for offset, x in raw_chunks(cfg.data_path, cfg.chunk_size):
        ids = [i - offset for i in selected_test if offset <= i < offset + len(x)]
        if ids:
            # сохраняем исходный порядок тестовых индексов ниже сортировкой по индексу
            test_raw_parts.extend((offset + i, x[i]) for i in ids)
    test_raw_parts.sort(key=lambda pair: pair[0])
    Xraw = np.asarray([row for _, row in test_raw_parts], dtype=np.float64)
    ytest = y[test_idx]
    # порядок test_idx может отличаться от отсортированного чтения файла
    order = np.argsort(test_idx)
    ytest = ytest[order]
    Xscaled = transformed(Xraw, preprocess)
    probabilities = model.predict_proba(Xscaled)
    predictions = model.predict(Xscaled)

    modes = ["full", "chunk"] if args.mode == "both" else [args.mode]
    results = []
    stat_objects = {}
    negative_rows = []
    import mlflow
    mlflow.set_tracking_uri(cfg.mlflow_tracking_uri)
    mlflow.set_experiment(cfg.experiment_name)
    for mode in modes:
        proc = psutil.Process()
        # запоминаем базовый RSS, чтобы потом оценить прирост памяти
        base_mem = proc.memory_info().rss / (1024 ** 2)
        start = time.perf_counter()
        stats = (fit_stats_full if mode == "full" else fit_stats_chunk)(
            cfg.data_path, train_normal_idx, cfg.chunk_size, preprocess, cfg.covariance_regularization)
        elapsed = time.perf_counter() - start
        peak_delta = max(0.0, proc.memory_info().rss / (1024 ** 2) - base_mem)
        # считаем расстояния на train, чтобы по квантилю выбрать порог
        train_dist = training_distances(cfg.data_path, train_normal_idx, cfg.chunk_size, preprocess, stats)
        distance_limit = float(np.quantile(train_dist, cfg.distance_quantile))
        stat_objects[mode] = stats

        # чужеродные входы (сдвиг среднего, неизвестное категориальное значение, выброс и переворот переданного класса рабочей модели)
        normal_mask = ytest == 0
        base = Xscaled[normal_mask]
        if len(base) == 0:
            raise ValueError("В тестовой части нет нормальных объектов для негативных контролей")
        rng = np.random.RandomState(cfg.random_seed)
        n_foreign = len(base)
        # сценарий 1 сдвигаем все признаки на константу
        shift = base + cfg.shift_strength
        # сценарий 2 одному признаку ставим значение далеко за максимумом train
        unknown_category = base.copy()
        unknown_category[:, min(1, base.shape[1]-1)] = stats["maximum"][min(1, base.shape[1]-1)] + 100.0
        # сценарий 3 добавляем большую константу к первым 10 признакам (выброс)
        outliers = base.copy()
        outliers[:, :min(10, outliers.shape[1])] += cfg.outlier_strength
        # сценарий 4 переворачиваем переданный класс, чтобы проверить реакцию на несогласованность
        flipped_prediction = 1 - predictions[normal_mask].astype(int)
        foreign_x = np.vstack([shift, unknown_category, outliers, base])
        foreign_prob = np.vstack([probabilities[normal_mask]] * 4)
        foreign_pred = np.concatenate([predictions[normal_mask], predictions[normal_mask],
                                       predictions[normal_mask], flipped_prediction])
        own_reject, own_score, _, _ = validator_score(Xscaled, probabilities, predictions,
                              stats, distance_limit, cfg.confidence_threshold)
        foreign_reject, foreign_score, _, _ = validator_score(foreign_x, foreign_prob, foreign_pred,
                              stats, distance_limit, cfg.confidence_threshold)
        scenario_names = ["mean_shift", "unknown_category", "outlier", "label_flip"]
        for scenario_i, scenario_name in enumerate(scenario_names):
            # вырезаем сегмент, соответствующий одному сценарию, и проверяем, что всё отклонено
            segment = foreign_reject[scenario_i*n_foreign:(scenario_i+1)*n_foreign]
            negative_rows.append({"mode": mode, "scenario": scenario_name,
                                  "expected": "REJECT",
                                  "actual_rejected": int(segment.sum()),
                                  "total": int(len(segment)),
                                  "all_rejected": bool(np.all(segment))})
        # объединяем свои тестовые и чужие объекты: чужие считаем положительным классом для метрик
        y_eval = np.concatenate([ytest, np.ones(len(foreign_x), dtype=np.int8)])
        rejected = np.concatenate([own_reject, foreign_reject])
        scores = np.concatenate([own_score, foreign_score])
        metric = metrics_for(y_eval, rejected, scores)
        # сравнение доли ложных отказов только на собственных нормальных тестовых данных
        metric["false_rejection_rate"] = float(np.mean(own_reject[normal_mask]))
        metric.update({"mode": mode, "train_time_sec": elapsed, "peak_rss_delta_mb": peak_delta,
                       "distance_threshold": distance_limit, "confidence_threshold": cfg.confidence_threshold,
                       "n_train_normal": int(stats["n_train_normal"]),
                       "n_test": int(len(ytest)), "n_foreign": int(len(foreign_x))})
        with mlflow.start_run(run_name=f"validator_{mode}") as run:
            metric["mlflow_run_id"] = run.info.run_id
            # логируем все параметры конфига и метрики в mlflow
            mlflow.log_params(cfg.model_dump(mode="json"))
            mlflow.log_param("mode", mode)
            mlflow.log_metrics({k: float(v) for k, v in metric.items()
                                if isinstance(v, (int, float, np.number)) and np.isfinite(v)})
            results.append(metric)

    # в both сохраняем статистики полного режима, а статистики чанков сравниваем с ними
    saved = stat_objects["full"] if "full" in stat_objects else stat_objects[modes[0]]
    np.savez_compressed(cfg.output_dir / "validator_params.npz", **saved,
                        distance_threshold=np.asarray(float(np.quantile(
                            training_distances(cfg.data_path, train_normal_idx, cfg.chunk_size,
                            preprocess, saved), cfg.distance_quantile))),
                        confidence_threshold=np.asarray(cfg.confidence_threshold))
    if "full" in stat_objects and "chunk" in stat_objects:
        # сравниваем статистики full и chunk (максимальное абсолютное расхождение по каждому полю)
        diffs = {k: float(np.max(np.abs(stat_objects["full"][k] - stat_objects["chunk"][k])))
                 for k in ["mean", "cov", "minimum", "maximum"]}
        for row in results:
            row.update({f"stats_max_abs_diff_{k}": v for k, v in diffs.items()})
    pd.DataFrame(results).to_csv(cfg.output_dir / "validator_metrics.csv", index=False)

    pd.DataFrame(negative_rows).to_csv(cfg.output_dir / "validator_negative.log", index=False)
    print(pd.DataFrame(results).to_string(index=False))


def training_distances(path, indices, chunk_size, preprocess, stats):
    # считает расстояния Махаланобиса для выбранных train индексов чанками
    selected = set(map(int, indices))
    distances = []
    for offset, x in raw_chunks(path, chunk_size):
        ids = [i - offset for i in selected if offset <= i < offset + len(x)]
        if ids:
            distances.append(mahalanobis(transformed(x[ids], preprocess), stats))
    return np.concatenate(distances)


if __name__ == "__main__":
    main()
