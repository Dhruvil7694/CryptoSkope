# python_service/features/technical.py
import pandas as pd
import numpy as np
from ta.momentum import RSIIndicator, StochasticOscillator
from ta.trend import MACD, EMAIndicator
from ta.volatility import BollingerBands, AverageTrueRange
from ta.volume import OnBalanceVolumeIndicator


def compute_technical_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add 20+ technical indicator columns to an OHLCV DataFrame.
    Input df must have: open, high, low, close, volume columns.
    Rows with NaN (start of rolling windows) are dropped.
    """
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Momentum
    df["rsi_14"] = RSIIndicator(close=close, window=14).rsi()

    # MACD
    macd_ind = MACD(close=close, window_slow=26, window_fast=12, window_sign=9)
    df["macd"] = macd_ind.macd()
    df["macd_signal"] = macd_ind.macd_signal()
    df["macd_diff"] = macd_ind.macd_diff()

    # Bollinger Bands
    bb = BollingerBands(close=close, window=20, window_dev=2)
    df["bb_upper"] = bb.bollinger_hband()
    df["bb_lower"] = bb.bollinger_lband()
    df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / (close + 1e-8)
    df["bb_pct"] = bb.bollinger_pband()

    # ATR
    df["atr_14"] = AverageTrueRange(
        high=high, low=low, close=close, window=14
    ).average_true_range()

    # OBV
    df["obv"] = OnBalanceVolumeIndicator(close=close, volume=volume).on_balance_volume()

    # EMAs
    for period in [9, 21, 50]:
        df[f"ema_{period}"] = EMAIndicator(close=close, window=period).ema_indicator()

    # Returns over n periods
    for period in [1, 4, 24]:
        df[f"return_{period}"] = close.pct_change(period)

    # Rolling volatility (std of returns over window)
    df["volatility_24h"] = close.pct_change().rolling(24).std()
    df["volatility_7d"] = close.pct_change().rolling(168).std()

    # Volume z-score (how unusual is current volume vs 24h mean)
    vol_mean = volume.rolling(24).mean()
    vol_std = volume.rolling(24).std().replace(0, 1e-8)
    df["volume_zscore"] = (volume - vol_mean) / vol_std

    # Stochastic
    stoch = StochasticOscillator(high=high, low=low, close=close)
    df["stoch_k"] = stoch.stoch()
    df["stoch_d"] = stoch.stoch_signal()

    # Price distance from EMAs (normalized by price)
    df["price_to_ema_21"] = (close - df["ema_21"]) / (df["ema_21"] + 1e-8)
    df["price_to_ema_50"] = (close - df["ema_50"]) / (df["ema_50"] + 1e-8)

    return df.dropna()
