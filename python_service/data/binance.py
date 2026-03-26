# python_service/data/binance.py
import httpx
import pandas as pd
from config import BINANCE_BASE


async def get_klines(symbol: str, interval: str = "1h", limit: int = 1000) -> list:
    """
    Fetch candlestick data from Binance public API (no key required).
    interval: 1m, 5m, 15m, 1h, 4h, 1d
    Binance returns max 1000 candles per call.
    """
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.get(f"{BINANCE_BASE}/klines", params={
            "symbol": symbol, "interval": interval, "limit": limit,
        })
        resp.raise_for_status()
        return resp.json()


async def get_klines_full(symbol: str, interval: str = "1h", days: int = 365) -> list:
    """Paginate to fetch more than 1000 candles."""
    import time
    interval_ms = {"1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000}
    step_ms = interval_ms.get(interval, 3_600_000)
    end_ms = int(time.time() * 1000)
    start_ms = end_ms - days * 86_400_000
    all_klines = []
    async with httpx.AsyncClient(timeout=15.0) as client:
        current = start_ms
        while current < end_ms:
            resp = await client.get(f"{BINANCE_BASE}/klines", params={
                "symbol": symbol, "interval": interval,
                "startTime": current, "limit": 1000,
            })
            resp.raise_for_status()
            batch = resp.json()
            if not batch:
                break
            all_klines.extend(batch)
            current = batch[-1][0] + step_ms
    return all_klines


async def get_ticker_24h(symbol: str) -> dict:
    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.get(f"{BINANCE_BASE}/ticker/24hr", params={"symbol": symbol})
        resp.raise_for_status()
        return resp.json()


def klines_to_dataframe(klines: list) -> pd.DataFrame:
    """Convert Binance klines list to OHLCV DataFrame."""
    df = pd.DataFrame(klines, columns=[
        "timestamp", "open", "high", "low", "close", "volume",
        "close_time", "quote_volume", "trades",
        "taker_buy_base", "taker_buy_quote", "ignore",
    ])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    df = df.set_index("timestamp")
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    return df[["open", "high", "low", "close", "volume"]]
