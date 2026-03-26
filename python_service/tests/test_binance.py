# python_service/tests/test_binance.py
import pytest
import respx
import httpx
from data.binance import get_klines, get_ticker_24h, klines_to_dataframe
import pandas as pd

MOCK_KLINES = [
    [1710000000000, "43000", "44000", "42000", "43500", "1234.5",
     1710003600000, "53000000", 5000, "600", "26000000", "0"],
] * 10


@pytest.mark.asyncio
@respx.mock
async def test_get_klines_returns_list():
    respx.get("https://api.binance.com/api/v3/klines").mock(
        return_value=httpx.Response(200, json=MOCK_KLINES)
    )
    result = await get_klines("BTCUSDT", interval="1h", limit=10)
    assert len(result) == 10
    assert len(result[0]) == 12  # Binance kline has 12 fields


@pytest.mark.asyncio
@respx.mock
async def test_get_ticker_24h():
    mock = {"symbol": "BTCUSDT", "lastPrice": "43500", "volume": "25000",
            "priceChangePercent": "2.5", "highPrice": "44500", "lowPrice": "42000"}
    respx.get("https://api.binance.com/api/v3/ticker/24hr").mock(
        return_value=httpx.Response(200, json=mock)
    )
    result = await get_ticker_24h("BTCUSDT")
    assert result["symbol"] == "BTCUSDT"
    assert "lastPrice" in result


def test_klines_to_dataframe_has_ohlcv_columns():
    df = klines_to_dataframe(MOCK_KLINES)
    assert isinstance(df, pd.DataFrame)
    for col in ["open", "high", "low", "close", "volume"]:
        assert col in df.columns
    assert df.index.name == "timestamp"
    assert df["close"].dtype == float
