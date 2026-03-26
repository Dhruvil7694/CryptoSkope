# python_service/model/train.py
import numpy as np
import pandas as pd
import joblib
import lightgbm as lgb
from pathlib import Path
from config import MODEL_DIR, MIN_TRAINING_SAMPLES

FEATURE_COLS = [
    "rsi_14", "macd", "macd_signal", "macd_diff",
    "bb_width", "bb_pct", "atr_14",
    "ema_9", "ema_21", "ema_50",
    "return_1", "return_4", "return_24",
    "volatility_24h", "volume_zscore",
    "stoch_k", "stoch_d",
    "price_to_ema_21", "price_to_ema_50",
    "sentiment_1h", "sentiment_24h",
    "news_volume_1h", "sentiment_momentum_1h",
]

HORIZONS = {
    "1h": 1,
    "24h": 24,
    "7d": 168,
}

def _probe_lgb_cuda() -> bool:
    """Return True only if LightGBM itself was compiled with CUDA support."""
    try:
        import torch
        if not torch.cuda.is_available():
            return False
        # Probe: attempt a minimal LightGBM CUDA fit; fall back if unsupported.
        import lightgbm as _lgb
        import numpy as _np
        _X = _np.random.randn(50, 2)
        _y = _np.random.randn(50)
        _m = _lgb.LGBMRegressor(n_estimators=1, device="cuda", verbosity=-1)
        _m.fit(_X, _y)
        return True
    except Exception:
        return False

_USE_GPU = _probe_lgb_cuda()


def _lgb_params(alpha: float) -> dict:
    return {
        "objective": "quantile",
        "alpha": alpha,
        "learning_rate": 0.05,
        "num_leaves": 63,
        "max_depth": 6,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "min_child_samples": 20,
        "n_jobs": -1,
        "verbosity": -1,
        "device": "cuda" if _USE_GPU else "cpu",
    }


def build_training_dataset(
    df: pd.DataFrame, horizon: str
) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    shift = HORIZONS[horizon]
    available = [c for c in FEATURE_COLS if c in df.columns]
    X = df[available].copy()
    y = df["close"].pct_change(-shift)
    mask = y.notna() & X.notna().all(axis=1)
    return X[mask], {horizon: y[mask]}


def train_quantile_models(
    X: pd.DataFrame,
    y: pd.Series,
    n_estimators: int = 500,
) -> dict[str, lgb.LGBMRegressor]:
    # Reserve 20% of data as validation set for early stopping.
    # early_stopping requires an eval_set; without it the callback raises ValueError.
    n_val = max(1, int(len(X) * 0.2))
    X_tr, X_val = X.iloc[:-n_val], X.iloc[-n_val:]
    y_tr, y_val = y.iloc[:-n_val], y.iloc[-n_val:]

    models = {}
    for label, alpha in [("p10", 0.1), ("p50", 0.5), ("p90", 0.9)]:
        m = lgb.LGBMRegressor(n_estimators=n_estimators, **_lgb_params(alpha))
        m.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(50, verbose=False),
                       lgb.log_evaluation(-1)],
        )
        models[label] = m
    return models


def train_all_horizons(df: pd.DataFrame) -> dict:
    if len(df) < MIN_TRAINING_SAMPLES:
        raise ValueError(f"Need at least {MIN_TRAINING_SAMPLES} samples, got {len(df)}")
    results = {}
    for horizon in HORIZONS:
        X, y_dict = build_training_dataset(df, horizon)
        if len(X) < MIN_TRAINING_SAMPLES:
            continue
        results[horizon] = train_quantile_models(X, y_dict[horizon])
    return results


def save_models(models: dict, symbol: str) -> Path:
    path = MODEL_DIR / f"{symbol.upper()}_models.pkl"
    joblib.dump(models, path)
    return path


def load_models(symbol: str) -> dict | None:
    path = MODEL_DIR / f"{symbol.upper()}_models.pkl"
    if not path.exists():
        return None
    return joblib.load(path)


def models_exist(symbol: str) -> bool:
    return (MODEL_DIR / f"{symbol.upper()}_models.pkl").exists()
