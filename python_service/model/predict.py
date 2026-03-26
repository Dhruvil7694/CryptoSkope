# python_service/model/predict.py
import numpy as np
import pandas as pd
from model.train import load_models, FEATURE_COLS, HORIZONS
from config import MODEL_DIR


def compute_confidence(
    p10: float,
    p50: float,
    p90: float,
    feature_freshness_seconds: float,
    n_training_samples: int,
    ohlc_gaps: int,
) -> float:
    """Composite confidence score in [0, 1]."""
    spread = abs(p90 - p10)
    mid = abs(p50) + 1e-8
    spread_score = max(0.0, 1.0 - spread / (mid * 0.5))

    freshness_score = max(0.0, 1.0 - feature_freshness_seconds / 7200)

    data_score = min(1.0, n_training_samples / 1000)

    gap_score = max(0.0, 1.0 - ohlc_gaps * 0.1)

    return round(
        0.4 * spread_score + 0.3 * freshness_score +
        0.2 * data_score + 0.1 * gap_score,
        3,
    )


def compute_regime_familiarity(
    current_features: np.ndarray, training_features: np.ndarray
) -> float:
    """How similar are current conditions to the training distribution?"""
    from sklearn.preprocessing import StandardScaler
    from sklearn.neighbors import NearestNeighbors

    if len(training_features) < 10:
        return 0.5
    try:
        scaler = StandardScaler()
        train_scaled = scaler.fit_transform(training_features)
        cur_scaled = scaler.transform(current_features.reshape(1, -1))
        nbrs = NearestNeighbors(n_neighbors=min(5, len(train_scaled))).fit(train_scaled)
        distances, _ = nbrs.kneighbors(cur_scaled)
        return round(max(0.0, 1.0 - float(distances.mean()) / 10), 3)
    except Exception:
        return 0.5


def run_prediction(
    symbol: str,
    features: dict[str, float],
    current_price: float,
    feature_freshness_seconds: float = 0.0,
    n_training_samples: int = 500,
    ohlc_gaps: int = 0,
) -> dict:
    """
    Load persisted models for symbol and return quantile predictions
    for all three horizons.
    Returns {horizon: {p10, p50, p90, direction, direction_confidence, confidence}}.
    """
    models_by_horizon = load_models(symbol)
    if models_by_horizon is None:
        raise FileNotFoundError(f"No trained model found for {symbol}")

    available_cols = [c for c in FEATURE_COLS if c in features]
    X = np.array([[features[c] for c in available_cols]])
    feature_df = pd.DataFrame(X, columns=available_cols)

    predictions = {}
    for horizon, horizon_models in models_by_horizon.items():
        p10_ret = float(horizon_models["p10"].predict(feature_df)[0])
        p50_ret = float(horizon_models["p50"].predict(feature_df)[0])
        p90_ret = float(horizon_models["p90"].predict(feature_df)[0])

        p10_price = round(current_price * (1 + p10_ret), 2)
        p50_price = round(current_price * (1 + p50_ret), 2)
        p90_price = round(current_price * (1 + p90_ret), 2)

        lo, mid, hi = sorted([p10_price, p50_price, p90_price])

        direction = "up" if mid > current_price else "down"
        spread = abs(hi - lo) + 1e-8
        dir_conf = round(min(0.95, 0.5 + abs(mid - current_price) / spread * 0.45), 3)

        confidence = compute_confidence(
            lo, mid, hi, feature_freshness_seconds, n_training_samples, ohlc_gaps
        )

        predictions[horizon] = {
            "p10": lo,
            "p50": mid,
            "p90": hi,
            "direction": direction,
            "direction_confidence": dir_conf,
            "confidence": confidence,
        }

    return predictions
