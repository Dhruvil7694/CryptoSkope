# python_service/tests/test_model.py
import pytest
import numpy as np
import pandas as pd
from model.train import build_training_dataset, train_quantile_models, FEATURE_COLS
from model.evaluate import walk_forward_backtest, directional_accuracy


def make_df(n=500):
    """Minimal feature df for testing — enough rows for walk-forward."""
    np.random.seed(0)
    close = 40000 + np.cumsum(np.random.randn(n) * 200)
    df = pd.DataFrame({"close": close}, index=pd.date_range("2024-01-01", periods=n, freq="h"))
    for col in FEATURE_COLS:
        df[col] = np.random.randn(n)
    df["coin_id"] = "BTC"
    return df


def test_build_training_dataset_returns_xy():
    df = make_df()
    X, y_dict = build_training_dataset(df, horizon="1h")
    assert X.shape[0] == y_dict["1h"].shape[0]
    assert X.shape[1] == len(FEATURE_COLS)


def test_train_quantile_models_returns_three_models():
    df = make_df()
    X, y_dict = build_training_dataset(df, horizon="1h")
    models = train_quantile_models(X, y_dict["1h"], n_estimators=10)
    assert "p10" in models
    assert "p50" in models
    assert "p90" in models


def test_directional_accuracy_perfect():
    y_true = np.array([0.01, 0.02, -0.01, -0.02])
    y_pred = np.array([0.005, 0.015, -0.005, -0.015])
    assert directional_accuracy(y_true, y_pred) == 1.0


def test_directional_accuracy_random():
    y_true = np.array([0.01, 0.02, -0.01, -0.02])
    y_pred = np.array([0.01, -0.01, 0.01, -0.01])
    assert directional_accuracy(y_true, y_pred) == 0.5


def test_walk_forward_backtest_returns_metrics():
    df = make_df(500)
    metrics = walk_forward_backtest(df, horizon="1h", n_rounds=2, n_estimators=5)
    assert "mae" in metrics
    assert "directional_accuracy" in metrics
    assert 0.0 <= metrics["directional_accuracy"] <= 1.0
