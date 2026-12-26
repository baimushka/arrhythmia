import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from configs.lab5_config import Lab5Config
from src.generator import (dataframe_sha256, generate, compare_to_reference, save_generation, _psi, _load_reference)

PARAMS = Path("reports/LAB4/validator_params.npz")

def cfg(**kwargs):
    return Lab5Config(reference_params_path=PARAMS, **kwargs)

def test_schema_and_ranges():
    with pytest.raises(ValidationError):
        Lab5Config(n_samples=0)
    with pytest.raises(ValidationError):
        Lab5Config(mean_shift=100)
    with pytest.raises(ValidationError):
        Lab5Config(anomaly_fraction=0.9, class_ratio_shift=0.2)

def test_output_shape_and_columns():
    frame = generate(cfg(n_samples=40, anomaly_fraction=0.25))
    assert frame.shape == (40, 280)
    assert frame.columns[0] == "feature_000"
    assert frame.columns[-1] == "is_anomaly"
    assert set(frame.is_anomaly.unique()) <= {0, 1}

def test_seed_reproducibility():
    first = generate(cfg(n_samples=32, random_seed=11))
    second = generate(cfg(n_samples=32, random_seed=11))
    assert dataframe_sha256(first) == dataframe_sha256(second)

def test_different_modes_differ():
    similar = generate(cfg(mode="similar", n_samples=50))
    random = generate(cfg(mode="random", n_samples=50))
    assert dataframe_sha256(similar) != dataframe_sha256(random)

def test_mean_shift_changes_distribution():
    base = generate(cfg(n_samples=100, anomaly_fraction=0))
    shifted = generate(cfg(n_samples=100, anomaly_fraction=0, mean_shift=2))
    assert abs(shifted.feature_000.mean() - base.feature_000.mean()) > 0.1

def test_class_ratio_changes_anomaly_share():
    base = generate(cfg(n_samples=100, anomaly_fraction=0.2))
    shifted = generate(cfg(n_samples=100, anomaly_fraction=0.2, class_ratio_shift=0.3))
    assert shifted.is_anomaly.mean() > base.is_anomaly.mean()

def test_label_flip_changes_labels():
    base = generate(cfg(n_samples=100, anomaly_fraction=0.2))
    flipped = generate(cfg(n_samples=100, anomaly_fraction=0.2, label_flip_fraction=0.5))
    assert not np.array_equal(base.is_anomaly.to_numpy(), flipped.is_anomaly.to_numpy())

def test_seasonality_changes_first_feature():
    base = generate(cfg(n_samples=100, anomaly_fraction=0))
    seasonal = generate(cfg(n_samples=100, anomaly_fraction=0, seasonality_strength=5))
    assert not np.allclose(base.feature_000, seasonal.feature_000)

def test_psi_handles_constant_and_shifted_values():
    assert _psi(np.ones(20), np.ones(20)) == 0.0
    assert _psi(np.arange(100, dtype=float), np.arange(100, dtype=float) + 30) > 0

def test_reference_parameters_are_loaded():
    mean, cov, minimum, maximum = _load_reference(PARAMS)
    assert mean.shape == (279,)
    assert cov.shape == (279, 279)
    assert minimum.shape == maximum.shape == (279,)

def test_metrics_compare_all_features():
    frame = generate(cfg(n_samples=30, anomaly_fraction=0))
    metrics = compare_to_reference(frame, PARAMS)
    assert len(metrics) == 279
    assert {"psi", "ks", "mean_reference", "mean_generated"} <= set(metrics.columns)

def test_save_generation_writes_csv_and_hash(tmp_path):
    config = cfg(n_samples=12, output_path=tmp_path / "out.csv", anomaly_fraction=0)
    frame, digest = save_generation(config)
    assert (tmp_path / "out.csv").exists()
    assert len(digest) == 64
    loaded = pd.read_csv(tmp_path / "out.csv")
    assert loaded.shape == frame.shape

def test_no_anomaly_and_all_anomaly_edges():
    no_anomaly = generate(cfg(n_samples=20, anomaly_fraction=0))
    all_anomaly = generate(cfg(n_samples=20, anomaly_fraction=1))
    assert no_anomaly.is_anomaly.sum() == 0
    assert all_anomaly.is_anomaly.sum() == 20


def test_reproducibility_broken_when_seed_changes():
    a = generate(cfg(n_samples=32, random_seed=11))
    b = generate(cfg(n_samples=32, random_seed=12))
    assert dataframe_sha256(a) != dataframe_sha256(b)


def test_reproducibility_broken_when_data_corrupted():
    a = generate(cfg(n_samples=32, random_seed=11))
    corrupted = a.copy()
    corrupted.iloc[0, 0] += 1e-6
    assert dataframe_sha256(corrupted) != dataframe_sha256(a)
