# python_service/features/sentiment.py
import math
import pandas as pd
from datetime import datetime, timezone
from data.cryptopanic import score_post, post_age_hours


def _time_decay_weight(age_hours: float) -> float:
    """Exponential decay: weight halves every 12 hours."""
    return math.exp(-0.0578 * age_hours)  # ln(2)/12 ≈ 0.0578


def compute_sentiment_features(
    posts: list[dict],
    windows_hours: list[int] = None,
) -> pd.DataFrame:
    """
    Compute time-decayed rolling sentiment scores from a list of CryptoPanic posts.
    Returns a single-row DataFrame with columns like sentiment_1h, sentiment_24h, etc.
    """
    if windows_hours is None:
        windows_hours = [1, 24, 168]

    row = {}
    for window in windows_hours:
        relevant = [p for p in posts if post_age_hours(p) <= window]
        if not relevant:
            row[f"sentiment_{window}h"] = 0.0
            row[f"news_volume_{window}h"] = 0
            row[f"sentiment_momentum_{window}h"] = 0.0
        else:
            scores = [score_post(p) for p in relevant]
            weights = [_time_decay_weight(post_age_hours(p)) for p in relevant]
            total_w = sum(weights) or 1e-8
            weighted_score = sum(s * w for s, w in zip(scores, weights)) / total_w
            row[f"sentiment_{window}h"] = round(weighted_score, 4)
            row[f"news_volume_{window}h"] = len(relevant)
            mid = window / 2
            first_half = [s for p, s in zip(relevant, scores) if post_age_hours(p) > mid]
            second_half = [s for p, s in zip(relevant, scores) if post_age_hours(p) <= mid]
            momentum = (sum(second_half) / len(second_half) if second_half else 0) - \
                       (sum(first_half) / len(first_half) if first_half else 0)
            row[f"sentiment_momentum_{window}h"] = round(momentum, 4)

    return pd.DataFrame([row])
