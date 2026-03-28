# python_service/main.py
import asyncio
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from config import SYMBOL_TO_ID
from cache import cache_get, cache_set

# ── service imports ────────────────────────────────────────────────────────────
from services.aggregate import get_aggregate
from services.scrape import scrape_page
from services.blockchain import get_balance
from services.risk import calculate_risk


# ── request models ─────────────────────────────────────────────────────────────
class SymbolRequest(BaseModel):
    symbol: str


class UrlRequest(BaseModel):
    url: str


class BlockchainRequest(BaseModel):
    address: str


class RiskRequest(BaseModel):
    symbol: str
    data: list[float] | None = None


# ── error helper ───────────────────────────────────────────────────────────────
def error(status: int, code: str, message: str, details: str = "") -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={
            "error": message,
            "code": code,
            "details": details,
            "request_id": str(uuid.uuid4()),
        },
    )


# ── prediction helpers ─────────────────────────────────────────────────────────
async def get_current_price(symbol: str) -> float:
    from data.coingecko import get_market_data

    data = await get_market_data(per_page=250)
    coin_id = SYMBOL_TO_ID[symbol.upper()]
    for coin in data:
        if coin["id"] == coin_id:
            return float(coin["current_price"])
    raise ValueError(f"Price not found for {symbol}")


async def predict_price(symbol: str) -> dict:
    """Assemble features and run inference. Trains on first call if model absent."""
    import pandas as pd

    from data.binance import get_klines_full, klines_to_dataframe
    from data.cryptopanic import get_posts
    from features.technical import compute_technical_features
    from features.sentiment import compute_sentiment_features
    from model.train import train_all_horizons, save_models, models_exist, FEATURE_COLS
    from model.predict import run_prediction
    import config

    sym = symbol.upper()
    binance_pair = config.SYMBOL_TO_BINANCE.get(sym)
    if not binance_pair:
        raise KeyError(sym)

    # Fetch OHLCV and build technical features
    klines = await get_klines_full(binance_pair, interval="1h", days=90)
    df = klines_to_dataframe(klines)
    df = compute_technical_features(df)

    # Attach sentiment (best-effort — never fails the pipeline)
    try:
        posts = await get_posts(sym)
        sent_df = compute_sentiment_features(posts)
        for col in sent_df.columns:
            df[col] = sent_df[col].iloc[0]
    except Exception:
        pass

    # Train if no persisted model exists for this symbol
    if not models_exist(sym):
        models = train_all_horizons(df)
        save_models(models, sym)

    # Use latest complete row for inference
    latest = df.iloc[-1]
    features = {col: float(latest[col]) for col in FEATURE_COLS if col in latest.index}
    current_price = float(latest["close"])
    freshness = 0.0  # features come from the latest candle, zero lag
    n_samples = len(df)

    return run_prediction(
        sym,
        features,
        current_price,
        feature_freshness_seconds=freshness,
        n_training_samples=n_samples,
    )


# ── startup warmup ─────────────────────────────────────────────────────────────
async def _warmup():
    """Pre-train BTC and ETH in background so first real requests are fast."""
    for sym in ["BTC", "ETH"]:
        try:
            await predict_price(sym)
        except Exception:
            pass  # best-effort; errors are logged inside predict_price


@asynccontextmanager
async def lifespan(app: FastAPI):
    asyncio.create_task(_warmup())
    yield


# ── app ────────────────────────────────────────────────────────────────────────
app = FastAPI(title="Crypto Prediction Service", lifespan=lifespan)


# ── endpoints ──────────────────────────────────────────────────────────────────
@app.post("/predict")
async def predict(req: SymbolRequest):
    sym = req.symbol.upper()
    if sym not in SYMBOL_TO_ID:
        return error(404, "SYMBOL_NOT_FOUND", f"Unknown symbol: {sym}")

    # Return cached result if fresh (TTL configured in config.py)
    cache_key = f"predict:{sym}"
    cached = await cache_get(cache_key)
    if cached:
        return cached

    try:
        predictions = await predict_price(sym)
        current_price = await get_current_price(sym)
    except FileNotFoundError:
        return error(
            503,
            "MODEL_NOT_READY",
            "Model not yet trained. Retry in ~60 seconds.",
            "Run POST /model/train to trigger training manually.",
        )
    except Exception as exc:
        return error(500, "INTERNAL_ERROR", "Prediction failed", str(exc))

    response = {
        "symbol": sym,
        "current_price": current_price,
        "predictions": predictions,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    await cache_set(cache_key, response)
    return response


@app.get("/aggregate")
async def aggregate():
    try:
        return await get_aggregate()
    except Exception as exc:
        return error(502, "UPSTREAM_FETCH_FAILED", "Aggregate data fetch failed", str(exc))


@app.post("/scrape")
async def scrape(req: UrlRequest):
    try:
        return await scrape_page(req.url)
    except ValueError as exc:
        return error(422, "UNSUPPORTED_CONTENT_TYPE", str(exc))
    except Exception as exc:
        return error(502, "UPSTREAM_FETCH_FAILED", "Scrape failed", str(exc))


@app.post("/blockchain/balance")
async def balance(req: BlockchainRequest):
    try:
        return await get_balance(req.address)
    except Exception as exc:
        return error(500, "INTERNAL_ERROR", "Balance lookup failed", str(exc))


@app.post("/risk")
async def risk(req: RiskRequest):
    if req.data is not None and len(req.data) < 30:
        return error(
            422,
            "INSUFFICIENT_DATA",
            "Minimum 30 data points required for VaR calculation",
            f"Received {len(req.data)} points",
        )
    try:
        return await calculate_risk(req.symbol, req.data)
    except Exception as exc:
        return error(500, "INTERNAL_ERROR", "Risk calculation failed", str(exc))
