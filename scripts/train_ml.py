from __future__ import annotations
import argparse, hashlib, os, sys, time
from pathlib import Path
import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import psutil
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (average_precision_score, f1_score, precision_score, recall_score, roc_auc_score)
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
    df = pd.read_csv(path, header=None, na_values="?")
    y = (df.iloc[:, -1] != 1).astype(int).to_numpy()
    return df.iloc[:, :-1].to_numpy(dtype=float), y

def precision_at_k(y, scores, k=20):
    k_eff = min(k, len(y))
    if k_eff == 0:
        return float("nan")
    idx = np.argsort(scores)[-k_eff:]
    return float(np.mean(y[idx]))

def bootstrap_auc_ci(y, scores, n_boot=500, seed=42):
    rng = np.random.RandomState(seed)
    values = []
    for _ in range(n_boot):
        idx = rng.randint(0, len(y), len(y))
        if np.unique(y[idx]).size == 2:
            values.append(roc_auc_score(y[idx], scores[idx]))
    if not values:
        return float("nan"), float("nan")
    return tuple(np.percentile(values, [2.5, 97.5]))

def prepare_split(X, y, config):
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=config.test_size, random_state=config.random_state,
        stratify=y
    )
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(imputer.fit_transform(Xtr))
    Xte = scaler.transform(imputer.transform(Xte))
    return Xtr, Xte, ytr, yte, imputer, scaler

def run(mode, X, y, config):
    Xtr, Xte, ytr, yte, imputer, scaler = prepare_split(X, y, config)
    dummy = DummyClassifier(strategy="most_frequent").fit(Xtr, ytr)
    dummy_f1 = f1_score(yte, dummy.predict(Xte), zero_division=0)

    model = SGDClassifier(
        loss="log_loss", alpha=config.sgd_alpha, random_state=config.random_state,
        max_iter=config.epochs if mode == "full" else 1,
        tol=None, shuffle=(mode == "full")
    )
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
    elapsed = time.perf_counter() - t0
    mem_delta = rss_mb() - mem0
    
    pred = model.predict(Xte)
    scores = model.predict_proba(Xte)[:, 1]
    lo, hi = bootstrap_auc_ci(yte, scores)
    metrics = {
        "mode": mode, "model": "SGDClassifier", "roc_auc": roc_auc_score(yte, scores),
        "roc_auc_lower": lo, "roc_auc_upper": hi,
        "pr_auc": average_precision_score(yte, scores),
        "precision_at_20": precision_at_k(yte, scores, 20),
        "precision": precision_score(yte, pred, zero_division=0),
        "recall": recall_score(yte, pred, zero_division=0),
        "f1": f1_score(yte, pred, zero_division=0), "dummy_f1": dummy_f1,
        "train_time_sec": elapsed, "rss_delta_mb": mem_delta,
        "n_train": len(ytr), "n_test": len(yte),
        "chunk_size": config.chunk_size if mode == "chunk" else "NA",
        "epochs": config.epochs
    }
    return model, {"imputer": imputer, "scaler": scaler}, metrics

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["full", "chunk"], required=True)
    args = parser.parse_args()
    config = Lab2Config()
    X, y = load_data(config.data_path)
    model, preprocess, metrics = run(args.mode, X, y, config)

    out = Path("reports/LAB2")
    out.mkdir(parents=True, exist_ok=True)
    model_path = out / f"model_{args.mode}.joblib"
    joblib.dump({"model": model, **preprocess}, model_path)
    metrics["model_sha256"] = sha256(model_path)
    pd.DataFrame([metrics]).to_csv(out / f"metrics_{args.mode}.csv", index=False)

    log_path = out / f"run_{args.mode}.log"
    with open(log_path, "w", encoding="utf-8") as f:
        for key, value in metrics.items():
            f.write(f"{key}={value}\n")
    print(pd.Series(metrics).to_string())

    mlflow.set_experiment("lab2_arrhythmia_sgd")
    with mlflow.start_run(run_name=f"sgd_{args.mode}"):
        mlflow.log_params(config.model_dump())
        mlflow.log_param("algorithm", "SGDClassifier")
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()
                            if isinstance(v, (int, float, np.number))})
        mlflow.log_artifact(str(model_path))
        mlflow.log_artifact(str(log_path))
