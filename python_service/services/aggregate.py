# python_service/services/aggregate.py
import asyncio
from data.coingecko import get_market_data, get_global_data


async def get_aggregate() -> dict:
    markets, global_data = await asyncio.gather(
        get_market_data(per_page=100),
        get_global_data(),
    )

    gdata = global_data.get("data", {})
    total_mc = gdata.get("total_market_cap", {}).get("usd", 0)
    mc_pct = gdata.get("market_cap_percentage", {})

    # Sort by 24h change for movers
    sorted_24h = sorted(
        [c for c in markets if c.get("price_change_percentage_24h") is not None],
        key=lambda c: c["price_change_percentage_24h"],
        reverse=True,
    )

    gainers = [
        {
            "symbol": c["symbol"].upper(),
            "name": c["id"],
            "change_pct": round(c["price_change_percentage_24h"], 2),
            "price": c["current_price"],
        }
        for c in sorted_24h[:5]
    ]
    losers = [
        {
            "symbol": c["symbol"].upper(),
            "name": c["id"],
            "change_pct": round(c["price_change_percentage_24h"], 2),
            "price": c["current_price"],
        }
        for c in sorted_24h[-5:]
    ]

    volume_leaders = sorted(
        markets, key=lambda c: c.get("total_volume", 0), reverse=True
    )[:5]

    return {
        "global": {
            "total_market_cap_usd": round(total_mc),
            "btc_dominance_pct": round(mc_pct.get("btc", 0), 1),
            "eth_dominance_pct": round(mc_pct.get("eth", 0), 1),
            "market_cap_change_24h_pct": round(
                gdata.get("market_cap_change_percentage_24h_usd", 0), 2
            ),
        },
        "top_movers_24h": {"gainers": gainers, "losers": losers},
        "volume_leaders": [
            {
                "symbol": c["symbol"].upper(),
                "volume_usd": round(c.get("total_volume", 0)),
            }
            for c in volume_leaders
        ],
    }
