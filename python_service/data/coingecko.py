# python_service/data/coingecko.py
import httpx
import asyncio
import time
from config import COINGECKO_BASE, COINGECKO_RATE_LIMIT


class _RateLimiter:
    def __init__(self, calls_per_minute: int):
        self._interval = 60.0 / calls_per_minute
        self._last_call = 0.0

    async def acquire(self):
        now = time.monotonic()
        wait = self._interval - (now - self._last_call)
        if wait > 0:
            await asyncio.sleep(wait)
        self._last_call = time.monotonic()


_limiter = _RateLimiter(COINGECKO_RATE_LIMIT)


async def _get(path: str, params: dict | None = None, retries: int = 4) -> dict | list:
    await _limiter.acquire()
    backoff = 2
    for attempt in range(retries):
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.get(f"{COINGECKO_BASE}{path}", params=params or {})
                if resp.status_code == 429:
                    await asyncio.sleep(backoff)
                    backoff *= 2
                    continue
                resp.raise_for_status()
                return resp.json()
        except (httpx.HTTPStatusError, httpx.RequestError):
            if attempt == retries - 1:
                raise
            await asyncio.sleep(backoff)
            backoff *= 2
    raise RuntimeError(f"CoinGecko {path} failed after {retries} retries")


async def get_market_data(vs_currency: str = "usd", per_page: int = 50) -> list[dict]:
    return await _get("/coins/markets", {
        "vs_currency": vs_currency,
        "order": "market_cap_desc",
        "per_page": per_page,
        "page": 1,
        "sparkline": True,
        "price_change_percentage": "1h,24h,7d",
    })


async def get_ohlc_history(coin_id: str, days: int = 365) -> list[list]:
    """Returns [[timestamp_ms, open, high, low, close], ...]"""
    return await _get(f"/coins/{coin_id}/ohlc", {"vs_currency": "usd", "days": days})


async def get_market_chart(coin_id: str, days: int = 90) -> dict:
    """Returns {prices: [[ts, price]], market_caps: [...], total_volumes: [...]}"""
    return await _get(f"/coins/{coin_id}/market_chart", {
        "vs_currency": "usd", "days": days, "interval": "daily",
    })


async def get_global_data() -> dict:
    return await _get("/global")


async def get_coin_detail(coin_id: str) -> dict:
    return await _get(f"/coins/{coin_id}", {
        "localization": False, "tickers": False,
        "community_data": False, "developer_data": False,
    })
