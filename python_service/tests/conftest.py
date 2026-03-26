# python_service/tests/conftest.py
import pytest
import pandas as pd
import numpy as np


@pytest.fixture
def sample_ohlcv_df():
    """200 rows of synthetic hourly OHLCV data for testing."""
    np.random.seed(42)
    n = 200
    close = 40000 + np.cumsum(np.random.randn(n) * 200)
    open_ = close + np.random.randn(n) * 50
    high = np.maximum(open_, close) + abs(np.random.randn(n) * 80)
    low = np.minimum(open_, close) - abs(np.random.randn(n) * 80)
    volume = abs(np.random.randn(n) * 1e6 + 5e6)
    index = pd.date_range("2025-01-01", periods=n, freq="h")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=index,
    )


@pytest.fixture
def sample_sentiment_posts():
    return [
        {"title": "Bitcoin surges to new highs", "votes": {"positive": 15, "negative": 2, "important": 5}, "published_at": "2026-03-22T10:00:00Z"},
        {"title": "Crypto market faces pressure", "votes": {"positive": 3, "negative": 12, "important": 1}, "published_at": "2026-03-22T09:00:00Z"},
    ]
