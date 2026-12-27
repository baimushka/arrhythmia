from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

FEATURES = [f"feature_{i:03d}" for i in range(279)]

def psi(reference, current, bins=10):
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    reference = reference[np.isfinite(reference)]
    current = current[np.isfinite(current)]
    if len(reference) == 0 or len(current) == 0:
        return 0.0
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    expected = np.histogram(reference, bins=edges)[0].astype(float)
    actual = np.histogram(current, bins=edges)[0].astype(float)
    expected = np.clip(expected / max(expected.sum(), 1), 1e-6, None)
    actual = np.clip(actual / max(actual.sum(), 1), 1e-6, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))

def window_metrics(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    feature_scores = [psi(reference[c], current[c]) for c in FEATURES]
    return {
        "feature_psi_mean": float(np.mean(feature_scores)),
        "feature_psi_max": float(np.max(feature_scores)),
        "reconstruction_error_psi": psi(reference["reconstruction_error"], current["reconstruction_error"]),
        "prediction_psi": psi(reference["prediction"], current["prediction"]),
        "n_rows": int(len(current)),
    }

def build_evidently_report(reference: pd.DataFrame, current: pd.DataFrame, html_path: Path) -> dict:
    try:
        from evidently.report import Report
        from evidently.metric_preset import DataDriftPreset
        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=reference[FEATURES], current_data=current[FEATURES])
        report.save_html(str(html_path))
        return {"available": True, "report": str(html_path), "library": "evidently"}
    except ImportError:
        return {"available": False, "reason": "Evidently не установлен в текущем окружении; интеграция включена и создаст HTML-отчёт после установки evidently.", "required_package": "evidently"}
