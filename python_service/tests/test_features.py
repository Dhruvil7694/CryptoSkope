# python_service/tests/test_features.py
import pytest
import pandas as pd
import numpy as np
from features.technical import compute_technical_features
from features.sentiment import compute_sentiment_features


def test_technical_features_adds_expected_columns(sample_ohlcv_df):
    result = compute_technical_features(sample_ohlcv_df.copy())
    expected_cols = [
        "rsi_14", "macd", "macd_signal", "macd_diff",
        "bb_upper", "bb_lower", "bb_width", "bb_pct",
        "atr_14", "obv", "ema_9", "ema_21", "ema_50",
        "return_1", "return_4", "return_24",
        "volatility_24h", "volume_zscore",
        "stoch_k", "stoch_d",
        "price_to_ema_21", "price_to_ema_50",
    ]
    for col in expected_cols:
        assert col in result.columns, f"Missing column: {col}"


def test_technical_features_no_leading_rows(sample_ohlcv_df):
    """dropna() must remove NaN rows created by rolling windows."""
    result = compute_technical_features(sample_ohlcv_df.copy())
    assert result.isnull().sum().sum() == 0


def test_technical_features_preserves_ohlcv(sample_ohlcv_df):
    result = compute_technical_features(sample_ohlcv_df.copy())
    assert "close" in result.columns
    assert len(result) < len(sample_ohlcv_df)  # NaN rows dropped


def test_sentiment_features_returns_scores(sample_sentiment_posts):
    # Posts are ~96h old (2026-03-22 vs 2026-03-26), so use 200h window to include them
    df = compute_sentiment_features(sample_sentiment_posts, windows_hours=[200])
    assert "sentiment_200h" in df.columns
    assert "news_volume_200h" in df.columns
    assert len(df) == 1  # one row per call (current snapshot)


def test_sentiment_features_empty_posts():
    df = compute_sentiment_features([], windows_hours=[1, 24])
    assert df["sentiment_1h"].iloc[0] == 0.0
    assert df["sentiment_24h"].iloc[0] == 0.0
