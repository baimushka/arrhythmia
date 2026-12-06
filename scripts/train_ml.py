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


def rss_mb():
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8192), b""):
            h.update(b)
    return h.hexdigest()


def load_data(path):
    df = pd.read_csv(path, header=None, na_values="?", low_memory=False)
    y = (pd.to_numeric(df.iloc[:, -1]).to_numpy() != 1).astype(int)
    X = df.iloc[:, :-1].to_numpy(dtype=float)
    X[~np.isfinite(X)] = np.nan
    return X, y


def precision_at_k(y, scores, k=20):
    k_eff = min(k, len(y))
    if k_eff == 0:
        return float("nan")
    idx = np.argsort(scores, kind="mergesort")[-k_eff:]
    return float(np.mean(y[idx]))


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


def bootstrap_intervals(y_true, scores, pred, dummy_pred, n_boot=500, seed=42):
    rng = np.random.RandomState(seed)
    samples = {k: [] for k in ["roc_auc", "pr_auc", "precision_at_20", "precision", "recall", "f1", "dummy_f1"]}
    
    for _ in range(n_boot):
        idx = rng.randint(0, len(y_true), len(y_true))
        s_y, s_s, s_p, s_d = y_true[idx], scores[idx], pred[idx], dummy_pred[idx]
        m = get_all_metrics(s_y, s_s, s_p, s_d)
        for k, v in m.items():
            if np.isfinite(v):
                samples[k].append(v)
                
    intervals = {}
    for k in samples:
        if samples[k]:
            lo, hi = np.percentile(samples[k], [2.5, 97.5])
        else:
            lo, hi = float("nan"), float("nan")
        intervals[f"{k}_lower"] = float(lo)
        intervals[f"{k}_upper"] = float(hi)
    return intervals


def prepare_split(X, y, config):
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=config.test_size, random_state=config.random_state, stratify=y
    )
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(imputer.fit_transform(Xtr))
    Xte = scaler.transform(imputer.transform(Xte))
    return Xtr, Xte, ytr, yte, imputer, scaler


def run(mode, X, y, config):
    Xtr, Xte, ytr, yte, imputer, scaler = prepare_split(X, y, config)
    dummy = DummyClassifier(strategy="most_frequent").fit(Xtr, ytr)
    dummy_pred = dummy.predict(Xte)

    model = SGDClassifier(
        loss="log_loss", alpha=config.sgd_alpha, random_state=config.random_state,
        max_iter=config.epochs if mode == "full" else 1,
        tol=None, shuffle=(mode == "full")
    )

    process = psutil.Process(os.getpid())
    peak_mem = [rss_mb()]
    def sample_mem():
        peak_mem[0] = max(peak_mem[0], process.memory_info().rss / (1024 * 1024))
    
    mem0 = rss_mb()
    t0 = time.perf_counter()
    
    if mode == "full":
        model.fit(Xtr, ytr)
    else:
        rng = np.random.RandomState(config.random_state)
        for epoch in range(config.epochs):
            order = rng.permutation(len(Xtr))
            for start in range(0, len(order), config.chunk_size):
                ids = order[start:start + config.chunk_size]
                model.partial_fit(Xtr[ids], ytr[ids], classes=np.array([0, 1]))
                sample_mem()
                
    elapsed = time.perf_counter() - t0
    sample_mem()
    peak_delta = max(0.0, peak_mem[0] - mem0)
    
    pred = model.predict(Xte)
    scores = model.predict_proba(Xte)[:, 1]
    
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["full", "chunk", "both"], required=True)
    args = parser.parse_args()
    config = Lab2Config()
    
    modes_to_run = ["full", "chunk"] if args.mode == "both" else [args.mode]
    out = Path("reports/LAB2")
    out.mkdir(parents=True, exist_ok=True)

    for mode in modes_to_run:
        X, y = load_data(config.data_path)
        model, preprocess, metrics = run(mode, X, y, config)

        model_path = out / f"model_{mode}.joblib"
        log_path = out / f"run_{mode}.log"
        metrics_path = out / f"metrics_{mode}.csv"

        mlflow.set_experiment(config.experiment_name)
        with mlflow.start_run(run_name=f"sgd_{mode}") as active_run:
            run_id = active_run.info.run_id
            metrics["mlflow_run_id"] = run_id

            joblib.dump({"model": model, **preprocess}, model_path)
            metrics["model_sha256"] = sha256(model_path)
            metrics["data_sha256"] = sha256(config.data_path)
            pd.DataFrame([metrics]).to_csv(metrics_path, index=False)

            with open(log_path, "w", encoding="utf-8") as f:
                for key, value in metrics.items():
                    f.write(f"{key}={value}\n")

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

        print(f"--- Режим {mode} завершен ---")
        print(pd.Series(metrics).to_string())

    if args.mode == "both":
        full = pd.read_csv(out / "metrics_full.csv").iloc[0]
        chunk = pd.read_csv(out / "metrics_chunk.csv").iloc[0]
        comparison = pd.DataFrame([full, chunk])
        comparison.to_csv(out / "ml_metrics.csv", index=False)
        
        if (out / "model_full.joblib").exists():
            shutil.copy2(out / "model_full.joblib", out / "ml_model.joblib")

if __name__ == "__main__":
    main()
