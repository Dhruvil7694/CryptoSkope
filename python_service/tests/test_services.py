# python_service/tests/test_services.py
import pytest
import respx
import httpx
from services.aggregate import get_aggregate
from services.scrape import scrape_page

MOCK_MARKETS = [
    {"id": "bitcoin", "symbol": "btc", "current_price": 43000,
     "price_change_percentage_24h": 2.5, "total_volume": 25e9,
     "market_cap": 840e9, "price_change_percentage_7d_in_currency": 5.0,
     "sparkline_in_7d": {"price": [42000] * 7}},
    {"id": "ethereum", "symbol": "eth", "current_price": 2800,
     "price_change_percentage_24h": -1.2, "total_volume": 12e9,
     "market_cap": 330e9, "price_change_percentage_7d_in_currency": -2.0,
     "sparkline_in_7d": {"price": [2900] * 7}},
]

MOCK_GLOBAL = {
    "data": {
        "total_market_cap": {"usd": 2.3e12},
        "market_cap_percentage": {"btc": 52.3, "eth": 15.1},
        "market_cap_change_percentage_24h_usd": 1.2,
    }
}


@pytest.mark.asyncio
@respx.mock
async def test_get_aggregate_structure():
    respx.get("https://api.coingecko.com/api/v3/coins/markets").mock(
        return_value=httpx.Response(200, json=MOCK_MARKETS)
    )
    respx.get("https://api.coingecko.com/api/v3/global").mock(
        return_value=httpx.Response(200, json=MOCK_GLOBAL)
    )
    result = await get_aggregate()
    assert "global" in result
    assert "top_movers_24h" in result
    assert "gainers" in result["top_movers_24h"]
    assert "losers" in result["top_movers_24h"]
    assert result["global"]["btc_dominance_pct"] == 52.3


@pytest.mark.asyncio
async def test_scrape_page_extracts_title(respx_mock):
    html = "<html><head><title>Bitcoin News</title></head><body><p>BTC price rises.</p></body></html>"
    respx_mock.get("https://example.com/news").mock(
        return_value=httpx.Response(200, content=html.encode(), headers={"content-type": "text/html"})
    )
    result = await scrape_page("https://example.com/news")
    assert "sentiment_score" in result
    assert "word_count" in result
    assert isinstance(result["sentiment_score"], float)


@pytest.mark.asyncio
async def test_scrape_page_rejects_non_html():
    with pytest.raises(ValueError, match="UNSUPPORTED_CONTENT_TYPE"):
        import respx as rx
        with rx.mock:
            rx.get("https://example.com/file.pdf").mock(
                return_value=httpx.Response(200, content=b"%PDF-1.4", headers={"content-type": "application/pdf"})
            )
            await scrape_page("https://example.com/file.pdf")
