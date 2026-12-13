from __future__ import annotations
import argparse
import hashlib
import os
import shutil
import sys
import time
from pathlib import Path
import joblib
import mlflow
import numpy as np
import pandas as pd
import psutil
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
sys.path.append(".")
from configs.lab2_config import Lab2Config

# Функция возвращает текущее потребление озу(RAM) процессом в мегабайтах (RSS)
def rss_mb(): 
    # memory_info().rss - резидентная память(сколько занимает прямо сейчас); делим на 1024^2 для перевода в МБ
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)

# Функция вычисляет SHA-256 хеш файла
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8192), b""):
            h.update(b)
    return h.hexdigest()

# Функция загружает и подготавливает данные из CSV
def load_data(path):
    # Чтение CSV без заголовка, "?" трактуем как NaN, low_memory=False - стабильные типы
    df = pd.read_csv(path, header=None, na_values="?", low_memory=False)
    # Целевая переменная: последний столбец; класс 1 заменяется на 0 (норма), остальные заменяются на 1 (аритмия)
    y = (pd.to_numeric(df.iloc[:, -1]).to_numpy() != 1).astype(int)
    # Признаки: все столбцы кроме последнего приводим к float
    X = df.iloc[:, :-1].to_numpy(dtype=float)
    # Заменяем бесконечности и NaN на np.nan (чтобы imputer их обработал)
    X[~np.isfinite(X)] = np.nan
    # Возвращаем матрицу признаков и вектор меток
    return X, y

# Функция вычисляет precision@k - долю положительных среди k самых уверенных предсказаний
def precision_at_k(y, scores, k=20):
    # Эффективное k - не больше длины выборки
    k_eff = min(k, len(y))
    # Если выборка пуста - возвращаем NaN
    if k_eff == 0:
        return float("nan")
    # Индексы k элементов с наибольшими scores (mergesort - стабильная сортировка)
    idx = np.argsort(scores, kind="mergesort")[-k_eff:]
    # Доля истинно положительных среди них
    return float(np.mean(y[idx]))

# Функция собирает все метрики качества в словарь
def get_all_metrics(y_true, scores, pred, dummy_pred):
    return {
        "roc_auc": roc_auc_score(y_true, scores) if len(np.unique(y_true)) == 2 else float("nan"),
        "pr_auc": average_precision_score(y_true, scores),
        "precision_at_20": precision_at_k(y_true, scores, 20),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "dummy_f1": f1_score(y_true, dummy_pred, zero_division=0),
    }

# Функция бутстрэп оценки доверительных интервалов метрик
def bootstrap_intervals(y_true, scores, pred, dummy_pred, n_boot=500, seed=42):
    # Генератор случайных чисел с фиксированным seed для воспроизводимости
    rng = np.random.RandomState(seed) 
    # Словарь для накопления значений каждой метрики по бутстрэп-выборкам
    samples = {k: [] for k in ["roc_auc", "pr_auc", "precision_at_20", "precision", "recall", "f1", "dummy_f1"]}
    # Цикл по числу бутстрэп итераций
    for _ in range(n_boot):
        idx = rng.randint(0, len(y_true), len(y_true))
        s_y, s_s, s_p, s_d = y_true[idx], scores[idx], pred[idx], dummy_pred[idx]
        m = get_all_metrics(s_y, s_s, s_p, s_d)
        for k, v in m.items():
            if np.isfinite(v):
                samples[k].append(v)
                
    intervals = {}
    # Для каждой метрики вычисляем 2.5% и 97.5% перцентили (95% ДИ)
    for k in samples:
        if samples[k]:
            lo, hi = np.percentile(samples[k], [2.5, 97.5])
        else:
            lo, hi = float("nan"), float("nan")
        intervals[f"{k}_lower"] = float(lo)
        intervals[f"{k}_upper"] = float(hi)
    return intervals

# Функция разбиения данных на train/test и предобработки
def prepare_split(X, y, config):
    # сохранение пропорций классов
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=config.test_size, random_state=config.random_state, stratify=y
    )
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    # Fit на train + transform train (обучение и применение)
    Xtr = scaler.fit_transform(imputer.fit_transform(Xtr))
    # Transform test только через transform (без fit - иначе утечка данных)
    Xte = scaler.transform(imputer.transform(Xte))
    # Возвращаем обработанные выборки и обученные препроцессоры
    return Xtr, Xte, ytr, yte, imputer, scaler

# Основная функция обучения и оценки для выбранного режима
def run(mode, X, y, config):
    # Подготовка данных (split + imputer + scaler)
    Xtr, Xte, ytr, yte, imputer, scaler = prepare_split(X, y, config)
    # Baseline: DummyClassifier, всегда предсказывает самый частый класс
    dummy = DummyClassifier(strategy="most_frequent").fit(Xtr, ytr)
    # Предсказания baseline на тесте
    dummy_pred = dummy.predict(Xte)
    
    # SGDClassifier с логистической функцией потерь (log_loss)
    model = SGDClassifier(
        loss="log_loss", alpha=config.sgd_alpha, random_state=config.random_state,
        # max_iter: полный режим - все эпохи, чанковый - 1 (обучение через partial_fit)
        max_iter=config.epochs if mode == "full" else 1,
        # tol=None - отключаем раннюю остановку по допуску (перемешивание только в полном режиме)
        tol=None, shuffle=(mode == "full") 
    )

    # Объект процесса для мониторинга памяти
    process = psutil.Process(os.getpid())
    # Список пикового потребления памяти (стартовое значение)
    peak_mem = [rss_mb()]
    # Вложенная функция обновления пикового значения RAM
    def sample_mem():
        peak_mem[0] = max(peak_mem[0], process.memory_info().rss / (1024 * 1024))

    mem0 = rss_mb()            # Замер памяти до обучения
    t0 = time.perf_counter()   # Замер времени до обучения (высокоточный таймер)
    
    if mode == "full":         # Полный режим: обычный fit на всей обучающей выборке
        model.fit(Xtr, ytr)
    else:                      # Чанковый режим: ручной цикл по эпохам и мини-батчам
        rng = np.random.RandomState(config.random_state)
        for epoch in range(config.epochs):
            # Случайная перестановка индексов train (shuffle)
            order = rng.permutation(len(Xtr))
            # Идём по перестановке блоками chunk_size
            for start in range(0, len(order), config.chunk_size):
                # Индексы текущего мини-батча
                ids = order[start:start + config.chunk_size]              
                # Инкрементальное обучение на батче (classes обязателен для первого вызова)
                model.partial_fit(Xtr[ids], ytr[ids], classes=np.array([0, 1]))
                # Замер памяти после батча
                sample_mem()

    elapsed = time.perf_counter() - t0         # Общее время обучения
    sample_mem()                               # Финальный замер памяти
    peak_delta = max(0.0, peak_mem[0] - mem0)  # Прирост пикового потребления RAM относительно старта
    
    pred = model.predict(Xte)                  # Бинарные предсказания на тесте
    scores = model.predict_proba(Xte)[:, 1]    # Вероятности класса 1 (аритмия) на тесте
    
    metrics = get_all_metrics(yte, scores, pred, dummy_pred)
    metrics.update(bootstrap_intervals(yte, scores, pred, dummy_pred, 
                                       n_boot=config.bootstrap_samples, seed=config.bootstrap_seed))
    
    metrics.update({
        "mode": mode, "model": "SGDClassifier",
        "train_time_sec": elapsed, "rss_delta_mb": peak_delta,
        "n_train": len(ytr), "n_test": len(yte),
        "chunk_size": config.chunk_size if mode == "chunk" else "NA",
        "epochs": config.epochs
    })
    return model, {"imputer": imputer, "scaler": scaler}, metrics

# Точка входа: разбор аргументов и запуск эксперимента
def main():
    # Создаём парсер аргументов командной строки
    parser = argparse.ArgumentParser()
    # Аргумент --mode: full (полный fit), chunk, both
    parser.add_argument("--mode", choices=["full", "chunk", "both"], required=True)
    args = parser.parse_args()
    # Создаём объект конфигурации Lab2Config
    config = Lab2Config()

    # Список режимов для запуска
    modes_to_run = ["full", "chunk"] if args.mode == "both" else [args.mode]
    # Директория для результатов
    out = Path("reports/LAB2")
    # Если директории нет создаем
    out.mkdir(parents=True, exist_ok=True)

     # Цикл по выбранным режимам
    for mode in modes_to_run:
        # Загружаем данные заново для каждого режима (чистый старт)
        X, y = load_data(config.data_path)
        # Обучаем модель и получаем препроцессоры и метрики
        model, preprocess, metrics = run(mode, X, y, config)

        model_path = out / f"model_{mode}.joblib"    # Путь для сохранения модели
        log_path = out / f"run_{mode}.log"           # Путь для лог-файла
        metrics_path = out / f"metrics_{mode}.csv"   # Путь для CSV с метриками

        # Устанавливаем название эксперимента в MLflow
        mlflow.set_experiment(config.experiment_name)
        # Открываем новый run MLflow с именем sgd_{mode}
        with mlflow.start_run(run_name=f"sgd_{mode}") as active_run:
            run_id = active_run.info.run_id
            metrics["mlflow_run_id"] = run_id

            # Сохраняем модель + imputer + scaler одним joblib-файлом
            joblib.dump({"model": model, **preprocess}, model_path)
            metrics["model_sha256"] = sha256(model_path)
            metrics["data_sha256"] = sha256(config.data_path)
            pd.DataFrame([metrics]).to_csv(metrics_path, index=False)

            with open(log_path, "w", encoding="utf-8") as f:
                for key, value in metrics.items():
                    f.write(f"{key}={value}\n")

            # Логируем все параметры конфигурации в MLflow (как строки)
            mlflow.log_params({key: str(value) for key, value in config.model_dump().items()})
            mlflow.log_param("algorithm", "SGDClassifier")
            mlflow.log_param("mode", mode)
            mlflow.log_metrics({
                key: float(value) for key, value in metrics.items() 
                if isinstance(value, (int, float, np.number)) and np.isfinite(value)
            })
            mlflow.log_artifact(str(model_path))
            mlflow.log_artifact(str(metrics_path))
            mlflow.log_artifact(str(log_path))

        print(f"Режим {mode} завершен")
        print(pd.Series(metrics).to_string())

    # Если запускали оба режима - делаем сводное сравнение
    if args.mode == "both":
        full = pd.read_csv(out / "metrics_full.csv").iloc[0]
        chunk = pd.read_csv(out / "metrics_chunk.csv").iloc[0]
        comparison = pd.DataFrame([full, chunk])
        comparison.to_csv(out / "ml_metrics.csv", index=False)
        
        if (out / "model_full.joblib").exists():
            shutil.copy2(out / "model_full.joblib", out / "ml_model.joblib")

# Запуск main() только при прямом вызове скрипта (не при импорте)
if __name__ == "__main__":
    main()
