# python_service/services/risk.py
import numpy as np

from config import SYMBOL_TO_ID
from data.coingecko import get_market_chart
from data.cryptopanic import get_posts, score_post


def _volatility(returns: np.ndarray) -> float:
    """Annualised volatility from hourly returns."""
    return float(np.std(returns) * np.sqrt(365 * 24))


def _max_drawdown(prices: np.ndarray) -> float:
    """Peak-to-trough drawdown as a negative fraction."""
    peak = prices[0]
    max_dd = 0.0
    for p in prices:
        if p > peak:
            peak = p
        dd = (peak - p) / (peak + 1e-8)
        if dd > max_dd:
            max_dd = dd
    return round(-max_dd, 4)


def _var_95(returns: np.ndarray) -> float:
    """Historical 5th-percentile return (negative = loss)."""
    return float(np.percentile(returns, 5))


async def calculate_risk(symbol: str, data: list[float] | None) -> dict:
    sym = symbol.upper()

    if data is not None and len(data) < 30:
        return {
            "code": "INSUFFICIENT_DATA",
            "error": "Minimum 30 data points required",
            "details": f"Got {len(data)}",
        }

    if data is None:
        coin_id = SYMBOL_TO_ID.get(sym)
        if not coin_id:
            return {"code": "SYMBOL_NOT_FOUND", "error": f"Unknown symbol: {sym}"}
        chart = await get_market_chart(coin_id, days=30)
        prices_raw = [p[1] for p in chart.get("prices", [])]
        if len(prices_raw) < 30:
            return {"code": "INSUFFICIENT_DATA", "error": "Not enough price history"}
        data = prices_raw
        data_source = "coingecko_30d"
    else:
        data_source = "caller_supplied"

    prices = np.array(data, dtype=float)
    returns = np.diff(prices) / (prices[:-1] + 1e-8)

    vol = round(_volatility(returns), 4)
    drawdown = _max_drawdown(prices)
    var95 = round(_var_95(returns), 4)

    # Sentiment risk (0=low risk, 1=high risk); negative sentiment → higher risk
    posts = await get_posts(sym)
    if posts:
        avg_sentiment = sum(score_post(p) for p in posts[-20:]) / min(20, len(posts))
        sentiment_risk = round(max(0.0, min(1.0, 0.5 - avg_sentiment * 0.5)), 3)
    else:
        sentiment_risk = 0.5

    # Liquidity risk proxy: high vol + large drawdown = higher risk
    liquidity_risk = round(min(1.0, abs(drawdown) + vol * 0.1), 3)

    # Composite risk score (weighted sum of normalised components)
    vol_norm = min(1.0, vol)
    dd_norm = min(1.0, abs(drawdown))
    var_norm = min(1.0, abs(var95) * 10)
    risk_score = round(
        0.35 * vol_norm
        + 0.25 * dd_norm
        + 0.20 * var_norm
        + 0.10 * sentiment_risk
        + 0.10 * liquidity_risk,
        3,
    )

    if risk_score < 0.3:
        label = "Low"
    elif risk_score < 0.6:
        label = "Moderate"
    else:
        label = "High"

    return {
        "symbol": sym,
        "risk_score": risk_score,
        "risk_label": label,
        "components": {
            "volatility_annualised": float(vol),
            "max_drawdown_30d": float(drawdown),
            "value_at_risk_95": float(var95),
            "sentiment_risk": float(sentiment_risk),
            "liquidity_risk": float(liquidity_risk),
        },
        "data_source": data_source,
        "data_points_used": len(data),
        "flags": [] if posts else ["SENTIMENT_UNAVAILABLE"],
        "interpretation": (
            f"{label} risk. Annualised volatility {vol:.1%}. "
            f"Max drawdown {abs(drawdown):.1%}. "
            f"VaR(95%) {var95:.2%} per period."
        ),
    }
