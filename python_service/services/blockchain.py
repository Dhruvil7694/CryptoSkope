# python_service/services/blockchain.py
import asyncio

from web3 import Web3

from config import RPC_ENDPOINTS

# Native token metadata per chain
_CHAIN_META = {
    "ethereum": {"symbol": "ETH", "decimals": 18},
    "bsc": {"symbol": "BNB", "decimals": 18},
    "theta": {"symbol": "THETA", "decimals": 18},
}

# Approximate USD prices used when live fetch is unavailable
_FALLBACK_PRICES = {"ETH": 2800.0, "BNB": 580.0, "THETA": 1.2}


def _fetch_balance_sync(rpc_url: str, chain: str, address: str) -> dict:
    meta = _CHAIN_META[chain]
    w3 = Web3(Web3.HTTPProvider(rpc_url, request_kwargs={"timeout": 5}))
    try:
        checksum = Web3.to_checksum_address(address)
    except Exception:
        raise ValueError(f"Invalid address: {address}")
    balance_wei = w3.eth.get_balance(checksum)
    balance_native = balance_wei / (10 ** meta["decimals"])
    price_usd = _FALLBACK_PRICES.get(meta["symbol"], 1.0)
    return {
        "balance_native": round(balance_native, 6),
        "native_symbol": meta["symbol"],
        "balance_usd": round(balance_native * price_usd, 2),
        "status": "ok",
    }


async def _get_balance_for_chain(chain: str, address: str) -> dict:
    rpc_url = RPC_ENDPOINTS.get(chain)
    meta = _CHAIN_META[chain]
    unavailable = {
        "balance_native": None,
        "native_symbol": meta["symbol"],
        "balance_usd": None,
        "status": "unavailable",
    }
    if not rpc_url:
        return unavailable
    try:
        loop = asyncio.get_event_loop()
        return await asyncio.wait_for(
            loop.run_in_executor(None, _fetch_balance_sync, rpc_url, chain, address),
            timeout=5.0,
        )
    except Exception:
        return unavailable


async def get_balance(address: str) -> dict:
    tasks = {chain: _get_balance_for_chain(chain, address) for chain in _CHAIN_META}
    results = await asyncio.gather(*tasks.values())
    chains = dict(zip(tasks.keys(), results))

    flags = [
        f"{chain.upper()}_RPC_UNAVAILABLE"
        for chain, data in chains.items()
        if data["status"] == "unavailable"
    ]

    total = sum(
        data["balance_usd"]
        for data in chains.values()
        if data["balance_usd"] is not None
    )

    return {
        "address": address,
        "chains": chains,
        "total_balance_usd": round(total, 2),
        "flags": flags,
    }
