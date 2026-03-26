# python_service/tests/test_coingecko.py
import pytest
import respx
import httpx
from unittest.mock import patch
from data.coingecko import get_market_data, get_ohlc_history, get_global_data
import data.coingecko as coingecko_module

MOCK_MARKETS = [
    {"id": "bitcoin", "symbol": "btc", "current_price": 43000,
     "market_cap": 840000000000, "total_volume": 25000000000,
     "price_change_percentage_24h": 2.5, "sparkline_in_7d": {"price": [42000]*7}},
]

MOCK_OHLC = [[1710000000000, 43000, 44000, 42000, 43500]] * 10

MOCK_GLOBAL = {"data": {"total_market_cap": {"usd": 2.3e12}, "market_cap_percentage": {"btc": 52.3}}}


@pytest.mark.asyncio
@respx.mock
async def test_get_market_data_returns_list():
    respx.get("https://api.coingecko.com/api/v3/coins/markets").mock(
        return_value=httpx.Response(200, json=MOCK_MARKETS)
    )
    with patch.object(coingecko_module._limiter, 'acquire', return_value=None):
        result = await get_market_data()
    assert isinstance(result, list)
    assert result[0]["symbol"] == "btc"


@pytest.mark.asyncio
@respx.mock
async def test_get_ohlc_history_returns_nested_list():
    respx.get("https://api.coingecko.com/api/v3/coins/bitcoin/ohlc").mock(
        return_value=httpx.Response(200, json=MOCK_OHLC)
    )
    with patch.object(coingecko_module._limiter, 'acquire', return_value=None):
        result = await get_ohlc_history("bitcoin", days=1)
    assert isinstance(result, list)
    assert len(result[0]) == 5  # [timestamp, open, high, low, close]


@pytest.mark.asyncio
@respx.mock
async def test_rate_limit_retry():
    """429 on first attempt should retry and succeed."""
    call_count = 0

    def side_effect(request):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return httpx.Response(429)
        return httpx.Response(200, json=MOCK_MARKETS)

    respx.get("https://api.coingecko.com/api/v3/coins/markets").mock(side_effect=side_effect)

    async def instant_sleep(_):
        pass

    with patch.object(coingecko_module._limiter, 'acquire', return_value=None), \
         patch('data.coingecko.asyncio.sleep', instant_sleep):
        result = await get_market_data()

    assert call_count == 2
    assert result[0]["symbol"] == "btc"


@pytest.mark.asyncio
@respx.mock
async def test_get_global_data():
    respx.get("https://api.coingecko.com/api/v3/global").mock(
        return_value=httpx.Response(200, json=MOCK_GLOBAL)
    )
    with patch.object(coingecko_module._limiter, 'acquire', return_value=None):
        result = await get_global_data()
    assert "data" in result
