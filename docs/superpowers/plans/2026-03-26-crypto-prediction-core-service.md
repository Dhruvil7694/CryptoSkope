# Crypto Prediction Core Service — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace all 5 stub endpoints in `python_service/` with real implementations: live market data, a LightGBM ensemble that returns quantile predictions (P10/P50/P90) at 1h/24h/7d horizons, and all supporting endpoints backed by real external APIs.

**Architecture:** A single FastAPI service restructured into focused modules — `data/` for API clients, `features/` for indicator computation, `model/` for training and inference, `services/` for per-endpoint business logic. External calls are async (httpx). Models are persisted to disk with joblib. Redis cache is optional (graceful degradation if absent).

**Tech Stack:** FastAPI, httpx, pandas, `ta` (technical indicators), LightGBM, joblib, VADER sentiment, trafilatura, sumy, web3.py, Redis (optional), pytest, respx (HTTP mocking), pytest-asyncio

---

## File Map

**Delete** (logic moves to structured modules):
- `python_service/blockchain.py`
- `python_service/data_processing.py`
- `python_service/ml_model.py`
- `python_service/risk_analysis.py`

**Modify:**
- `python_service/main.py` — restructure routes, add startup handler, error middleware
- `python_service/requirements.txt` — replace with full production deps

**Create:**
```
python_service/
├── config.py                  # env vars, coin mappings, RPC URLs
├── cache.py                   # Redis wrapper with graceful fallback
├── Dockerfile
├── data/
│   ├── __init__.py
│   ├── coingecko.py           # rate-limited async CoinGecko client
│   ├── binance.py             # Binance public REST client
│   └── cryptopanic.py        # CryptoPanic news + sentiment client
├── features/
│   ├── __init__.py
│   ├── technical.py           # RSI, MACD, BB, ATR, OBV, EMA, returns
│   └── sentiment.py           # rolling sentiment aggregation
├── model/
│   ├── __init__.py
│   ├── train.py               # training pipeline: 9 LightGBM models
│   ├── evaluate.py            # walk-forward backtesting, metrics
│   └── predict.py             # load models, run inference, confidence score
├── services/
│   ├── __init__.py
│   ├── aggregate.py           # /aggregate: real cross-coin stats
│   ├── scrape.py              # /scrape: trafilatura + VADER + sumy
│   ├── blockchain.py          # /blockchain/balance: multi-chain free RPCs
│   └── risk.py                # /risk: volatility, drawdown, VaR, sentiment
├── model_artifacts/
│   └── .gitkeep
└── tests/
    ├── conftest.py
    ├── test_coingecko.py
    ├── test_binance.py
    ├── test_features.py
    ├── test_model.py
    ├── test_services.py
    └── test_endpoints.py
```

Also create in repo root:
- `docker-compose.yml`
- `.env.example`

---

## Task 1: Requirements + Config + Project Structure

**Files:**
- Modify: `python_service/requirements.txt`
- Create: `python_service/config.py`
- Create: `python_service/data/__init__.py`
- Create: `python_service/features/__init__.py`
- Create: `python_service/model/__init__.py`
- Create: `python_service/services/__init__.py`
- Create: `python_service/model_artifacts/.gitkeep`
- Create: `python_service/tests/conftest.py`

- [ ] **Step 1: Replace requirements.txt**

```
# python_service/requirements.txt
fastapi==0.115.0
uvicorn[standard]==0.30.0
pydantic==2.7.0
httpx==0.27.0
pandas==2.2.2
numpy==1.26.4
ta==0.11.0
lightgbm==4.5.0
joblib==1.4.2
scikit-learn==1.5.0
vaderSentiment==3.3.2
trafilatura==1.12.0
sumy==0.11.0
nltk==3.9.1
web3==7.4.0
redis==5.0.8
respx==0.21.1
pytest==8.2.2
pytest-asyncio==0.23.7
python-dotenv==1.0.1
```

- [ ] **Step 2: Create config.py**

```python
# python_service/config.py
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent
MODEL_DIR = BASE_DIR / "model_artifacts"
MODEL_DIR.mkdir(exist_ok=True)

CRYPTOPANIC_API_KEY = os.getenv("CRYPTOPANIC_API_KEY", "")
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")

COINGECKO_BASE = "https://api.coingecko.com/api/v3"
BINANCE_BASE = "https://api.binance.com/api/v3"
CRYPTOPANIC_BASE = "https://cryptopanic.com/api/v1"

RPC_ENDPOINTS = {
    "ethereum": "https://eth.llamarpc.com",
    "ethereum_backup": "https://rpc.ankr.com/eth",
    "bsc": "https://bsc-dataseed.binance.org",
    "theta": "https://eth-rpc-api.thetatoken.org/rpc",
}

# CoinGecko coin IDs for supported symbols
SYMBOL_TO_ID = {
    "BTC": "bitcoin",
    "ETH": "ethereum",
    "THETA": "theta-token",
    "TFUEL": "theta-fuel",
    "BNB": "binancecoin",
    "SOL": "solana",
    "ADA": "cardano",
    "DOT": "polkadot",
    "MATIC": "matic-network",
    "AVAX": "avalanche-2",
}

# Binance trading pairs for supported symbols
SYMBOL_TO_BINANCE = {
    "BTC": "BTCUSDT",
    "ETH": "ETHUSDT",
    "THETA": "THETAUSDT",
    "TFUEL": "TFUELUSDT",
    "BNB": "BNBUSDT",
    "SOL": "SOLUSDT",
    "ADA": "ADAUSDT",
    "DOT": "DOTUSDT",
    "MATIC": "MATICUSDT",
    "AVAX": "AVAXUSDT",
}

MIN_TRAINING_SAMPLES = 200   # below this, skip training for a coin
PREDICTION_CACHE_TTL = 60    # seconds
COINGECKO_RATE_LIMIT = 8     # calls per minute (conservative free tier)
```

- [ ] **Step 3: Create empty __init__.py files and .gitkeep**

```bash
cd python_service
mkdir -p data features model services model_artifacts tests
touch data/__init__.py features/__init__.py model/__init__.py services/__init__.py
touch model_artifacts/.gitkeep
```

- [ ] **Step 4: Create tests/conftest.py**

```python
# python_service/tests/conftest.py
import pytest
import pandas as pd
import numpy as np


@pytest.fixture
def sample_ohlcv_df():
    """200 rows of synthetic hourly OHLCV data for testing."""
    np.random.seed(42)
    n = 200
    close = 40000 + np.cumsum(np.random.randn(n) * 200)
    open_ = close + np.random.randn(n) * 50
    high = np.maximum(open_, close) + abs(np.random.randn(n) * 80)
    low = np.minimum(open_, close) - abs(np.random.randn(n) * 80)
    volume = abs(np.random.randn(n) * 1e6 + 5e6)
    index = pd.date_range("2025-01-01", periods=n, freq="h")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=index,
    )


@pytest.fixture
def sample_sentiment_posts():
    return [
        {"title": "Bitcoin surges to new highs", "votes": {"positive": 15, "negative": 2, "important": 5}, "published_at": "2026-03-22T10:00:00Z"},
        {"title": "Crypto market faces pressure", "votes": {"positive": 3, "negative": 12, "important": 1}, "published_at": "2026-03-22T09:00:00Z"},
    ]
```

- [ ] **Step 5: Install dependencies**

```bash
cd python_service
pip install -r requirements.txt
```

Expected: all packages install without errors. If LightGBM CUDA fails, the CPU fallback still works — CUDA is detected at runtime.

- [ ] **Step 6: Commit**

```bash
git add python_service/requirements.txt python_service/config.py \
        python_service/data/__init__.py python_service/features/__init__.py \
        python_service/model/__init__.py python_service/services/__init__.py \
        python_service/model_artifacts/.gitkeep python_service/tests/conftest.py
git commit -m "feat: restructure python_service — add modules and production deps"
```

---

## Task 2: CoinGecko Client

**Files:**
- Create: `python_service/data/coingecko.py`
- Create: `python_service/tests/test_coingecko.py`

- [ ] **Step 1: Write the failing tests**

```python
# python_service/tests/test_coingecko.py
import pytest
import respx
import httpx
from data.coingecko import get_market_data, get_ohlc_history, get_global_data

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
    result = await get_market_data()
    assert isinstance(result, list)
    assert result[0]["symbol"] == "btc"


@pytest.mark.asyncio
@respx.mock
async def test_get_ohlc_history_returns_nested_list():
    respx.get("https://api.coingecko.com/api/v3/coins/bitcoin/ohlc").mock(
        return_value=httpx.Response(200, json=MOCK_OHLC)
    )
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
    result = await get_market_data()
    assert call_count == 2
    assert result[0]["symbol"] == "btc"


@pytest.mark.asyncio
@respx.mock
async def test_get_global_data():
    respx.get("https://api.coingecko.com/api/v3/global").mock(
        return_value=httpx.Response(200, json=MOCK_GLOBAL)
    )
    result = await get_global_data()
    assert "data" in result
```

- [ ] **Step 2: Run tests — expect FAIL (module not found)**

```bash
cd python_service
pytest tests/test_coingecko.py -v
```

Expected: `ModuleNotFoundError: No module named 'data.coingecko'`

- [ ] **Step 3: Implement coingecko.py**

```python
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
```

- [ ] **Step 4: Run tests — expect PASS**

```bash
cd python_service
pytest tests/test_coingecko.py -v
```

Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add python_service/data/coingecko.py python_service/tests/test_coingecko.py
git commit -m "feat: add CoinGecko async client with rate limiting and retry"
```

---

## Task 3: Binance + CryptoPanic Clients

**Files:**
- Create: `python_service/data/binance.py`
- Create: `python_service/data/cryptopanic.py`
- Create: `python_service/tests/test_binance.py`

- [ ] **Step 1: Write failing tests**

```python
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
```

- [ ] **Step 2: Run — expect FAIL**

```bash
pytest tests/test_binance.py -v
```

- [ ] **Step 3: Implement binance.py**

```python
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
```

- [ ] **Step 4: Implement cryptopanic.py**

```python
# python_service/data/cryptopanic.py
import httpx
from datetime import datetime, timezone
from config import CRYPTOPANIC_BASE, CRYPTOPANIC_API_KEY


async def get_posts(currency: str, limit: int = 50) -> list[dict]:
    """
    Fetch news posts for a coin. Returns [] if no API key is configured.
    Each post: {title, votes: {positive, negative, important}, published_at}
    """
    if not CRYPTOPANIC_API_KEY:
        return []
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(f"{CRYPTOPANIC_BASE}/posts/", params={
                "auth_token": CRYPTOPANIC_API_KEY,
                "currencies": currency,
                "kind": "news",
                "public": "true",
            })
            resp.raise_for_status()
            return resp.json().get("results", [])
    except Exception:
        return []


def score_post(post: dict) -> float:
    """
    Convert vote counts to a sentiment score in [-1, 1].
    positive votes → positive, negative votes → negative.
    """
    votes = post.get("votes") or {}
    pos = votes.get("positive", 0) or 0
    neg = votes.get("negative", 0) or 0
    total = pos + neg
    if total == 0:
        return 0.0
    return (pos - neg) / total


def post_age_hours(post: dict) -> float:
    """Hours since the post was published."""
    pub = post.get("published_at", "")
    try:
        ts = datetime.fromisoformat(pub.replace("Z", "+00:00"))
        now = datetime.now(timezone.utc)
        return (now - ts).total_seconds() / 3600
    except Exception:
        return 999.0
```

- [ ] **Step 5: Run tests — expect PASS**

```bash
pytest tests/test_binance.py -v
```

Expected: 3 passed

- [ ] **Step 6: Commit**

```bash
git add python_service/data/binance.py python_service/data/cryptopanic.py \
        python_service/tests/test_binance.py
git commit -m "feat: add Binance and CryptoPanic data clients"
```

---

## Task 4: Feature Engineering

**Files:**
- Create: `python_service/features/technical.py`
- Create: `python_service/features/sentiment.py`
- Create: `python_service/tests/test_features.py`

- [ ] **Step 1: Write failing tests**

```python
# python_service/tests/test_features.py
import pytest
import pandas as pd
import numpy as np
from features.technical import compute_technical_features
from features.sentiment import compute_sentiment_features


def test_technical_features_adds_expected_columns(sample_ohlcv_df):
    result = compute_technical_features(sample_ohlcv_df.copy())
    expected_cols = [
        "rsi_14", "macd", "macd_signal", "macd_diff",
        "bb_upper", "bb_lower", "bb_width", "bb_pct",
        "atr_14", "obv", "ema_9", "ema_21", "ema_50",
        "return_1", "return_4", "return_24",
        "volatility_24h", "volume_zscore",
        "stoch_k", "stoch_d",
        "price_to_ema_21", "price_to_ema_50",
    ]
    for col in expected_cols:
        assert col in result.columns, f"Missing column: {col}"


def test_technical_features_no_leading_rows(sample_ohlcv_df):
    """dropna() must remove NaN rows created by rolling windows."""
    result = compute_technical_features(sample_ohlcv_df.copy())
    assert result.isnull().sum().sum() == 0


def test_technical_features_preserves_ohlcv(sample_ohlcv_df):
    result = compute_technical_features(sample_ohlcv_df.copy())
    assert "close" in result.columns
    assert len(result) < len(sample_ohlcv_df)  # NaN rows dropped


def test_sentiment_features_returns_scores(sample_sentiment_posts):
    df = compute_sentiment_features(sample_sentiment_posts, windows_hours=[1, 24])
    assert "sentiment_1h" in df.columns
    assert "sentiment_24h" in df.columns
    assert "news_volume_1h" in df.columns
    assert len(df) == 1  # one row per call (current snapshot)


def test_sentiment_features_empty_posts():
    df = compute_sentiment_features([], windows_hours=[1, 24])
    assert df["sentiment_1h"].iloc[0] == 0.0
    assert df["sentiment_24h"].iloc[0] == 0.0
```

- [ ] **Step 2: Run — expect FAIL**

```bash
pytest tests/test_features.py -v
```

- [ ] **Step 3: Implement technical.py**

```python
# python_service/features/technical.py
import pandas as pd
import numpy as np
from ta.momentum import RSIIndicator, StochasticOscillator
from ta.trend import MACD, EMAIndicator
from ta.volatility import BollingerBands, AverageTrueRange
from ta.volume import OnBalanceVolumeIndicator


def compute_technical_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add 20+ technical indicator columns to an OHLCV DataFrame.
    Input df must have: open, high, low, close, volume columns.
    Rows with NaN (start of rolling windows) are dropped.
    """
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Momentum
    df["rsi_14"] = RSIIndicator(close=close, window=14).rsi()

    # MACD
    macd_ind = MACD(close=close, window_slow=26, window_fast=12, window_sign=9)
    df["macd"] = macd_ind.macd()
    df["macd_signal"] = macd_ind.macd_signal()
    df["macd_diff"] = macd_ind.macd_diff()

    # Bollinger Bands
    bb = BollingerBands(close=close, window=20, window_dev=2)
    df["bb_upper"] = bb.bollinger_hband()
    df["bb_lower"] = bb.bollinger_lband()
    df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / (close + 1e-8)
    df["bb_pct"] = bb.bollinger_pband()

    # ATR
    df["atr_14"] = AverageTrueRange(
        high=high, low=low, close=close, window=14
    ).average_true_range()

    # OBV
    df["obv"] = OnBalanceVolumeIndicator(close=close, volume=volume).on_balance_volume()

    # EMAs
    for period in [9, 21, 50]:
        df[f"ema_{period}"] = EMAIndicator(close=close, window=period).ema_indicator()

    # Returns over n periods
    for period in [1, 4, 24]:
        df[f"return_{period}"] = close.pct_change(period)

    # Rolling volatility (std of returns over window)
    df["volatility_24h"] = close.pct_change().rolling(24).std()
    df["volatility_7d"] = close.pct_change().rolling(168).std()

    # Volume z-score (how unusual is current volume vs 24h mean)
    vol_mean = volume.rolling(24).mean()
    vol_std = volume.rolling(24).std().replace(0, 1e-8)
    df["volume_zscore"] = (volume - vol_mean) / vol_std

    # Stochastic
    stoch = StochasticOscillator(high=high, low=low, close=close)
    df["stoch_k"] = stoch.stoch()
    df["stoch_d"] = stoch.stoch_signal()

    # Price distance from EMAs (normalized by price)
    df["price_to_ema_21"] = (close - df["ema_21"]) / (df["ema_21"] + 1e-8)
    df["price_to_ema_50"] = (close - df["ema_50"]) / (df["ema_50"] + 1e-8)

    return df.dropna()
```

- [ ] **Step 4: Implement sentiment.py**

```python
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
            # Momentum: compare first vs second half of the window
            mid = window / 2
            first_half = [s for p, s in zip(relevant, scores) if post_age_hours(p) > mid]
            second_half = [s for p, s in zip(relevant, scores) if post_age_hours(p) <= mid]
            momentum = (sum(second_half) / len(second_half) if second_half else 0) - \
                       (sum(first_half) / len(first_half) if first_half else 0)
            row[f"sentiment_momentum_{window}h"] = round(momentum, 4)

    return pd.DataFrame([row])
```

- [ ] **Step 5: Run tests — expect PASS**

```bash
pytest tests/test_features.py -v
```

Expected: 5 passed

- [ ] **Step 6: Commit**

```bash
git add python_service/features/technical.py python_service/features/sentiment.py \
        python_service/tests/test_features.py
git commit -m "feat: add technical and sentiment feature engineering"
```

---

## Task 5: LightGBM Training Pipeline

**Files:**
- Create: `python_service/model/train.py`
- Create: `python_service/model/evaluate.py`
- Create: `python_service/tests/test_model.py`

- [ ] **Step 1: Write failing tests**

```python
# python_service/tests/test_model.py
import pytest
import numpy as np
import pandas as pd
from model.train import build_training_dataset, train_quantile_models, FEATURE_COLS
from model.evaluate import walk_forward_backtest, directional_accuracy


def make_df(n=500):
    """Minimal feature df for testing — enough rows for walk-forward."""
    np.random.seed(0)
    close = 40000 + np.cumsum(np.random.randn(n) * 200)
    df = pd.DataFrame({"close": close}, index=pd.date_range("2024-01-01", periods=n, freq="h"))
    for col in FEATURE_COLS:
        df[col] = np.random.randn(n)
    df["coin_id"] = "BTC"
    df["target_1h"] = df["close"].pct_change(-1)
    df["target_24h"] = df["close"].pct_change(-24)
    df["target_7d"] = df["close"].pct_change(-168)
    return df.dropna()


def test_build_training_dataset_returns_xy():
    df = make_df()
    X, y_dict = build_training_dataset(df, horizon="1h")
    assert X.shape[0] == y_dict["1h"].shape[0]
    assert X.shape[1] == len(FEATURE_COLS)


def test_train_quantile_models_returns_three_models():
    df = make_df()
    X, y_dict = build_training_dataset(df, horizon="1h")
    models = train_quantile_models(X, y_dict["1h"], n_estimators=10)
    assert "p10" in models
    assert "p50" in models
    assert "p90" in models


def test_directional_accuracy_perfect():
    y_true = np.array([0.01, 0.02, -0.01, -0.02])
    y_pred = np.array([0.005, 0.015, -0.005, -0.015])
    assert directional_accuracy(y_true, y_pred) == 1.0


def test_directional_accuracy_random():
    y_true = np.array([0.01, 0.02, -0.01, -0.02])
    y_pred = np.array([0.01, -0.01, 0.01, -0.01])
    assert directional_accuracy(y_true, y_pred) == 0.5


def test_walk_forward_backtest_returns_metrics():
    df = make_df(500)
    metrics = walk_forward_backtest(df, horizon="1h", n_rounds=2, n_estimators=5)
    assert "mae" in metrics
    assert "directional_accuracy" in metrics
    assert 0.0 <= metrics["directional_accuracy"] <= 1.0
```

- [ ] **Step 2: Run — expect FAIL**

```bash
pytest tests/test_model.py -v
```

- [ ] **Step 3: Implement model/evaluate.py**

```python
# python_service/model/evaluate.py
import numpy as np
import pandas as pd


def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Fraction of predictions where predicted direction matches actual direction."""
    correct = np.sign(y_true) == np.sign(y_pred)
    return float(correct.mean())


def walk_forward_backtest(
    df: pd.DataFrame,
    horizon: str,
    n_rounds: int = 4,
    n_estimators: int = 200,
) -> dict:
    """
    Walk-forward validation: expand training window, test on next block.
    Returns averaged metrics across all rounds.
    """
    from model.train import build_training_dataset, train_quantile_models, FEATURE_COLS

    n = len(df)
    fold_size = n // (n_rounds + 1)
    mae_scores, dir_scores, coverage_scores = [], [], []

    for i in range(n_rounds):
        train_end = fold_size * (i + 1)
        test_end = min(train_end + fold_size, n)
        train_df = df.iloc[:train_end]
        test_df = df.iloc[train_end:test_end]
        if len(train_df) < 50 or len(test_df) < 10:
            continue
        X_train, y_train_dict = build_training_dataset(train_df, horizon)
        models = train_quantile_models(X_train, y_train_dict[horizon], n_estimators)
        X_test, y_test_dict = build_training_dataset(test_df, horizon)
        y_true = y_test_dict[horizon].values
        p50_pred = models["p50"].predict(X_test)
        p10_pred = models["p10"].predict(X_test)
        p90_pred = models["p90"].predict(X_test)
        mae_scores.append(np.mean(np.abs(y_true - p50_pred)))
        dir_scores.append(directional_accuracy(y_true, p50_pred))
        # Quantile coverage: how often is actual within [p10, p90]
        in_range = np.mean((y_true >= p10_pred) & (y_true <= p90_pred))
        coverage_scores.append(in_range)

    return {
        "mae": float(np.mean(mae_scores)) if mae_scores else float("nan"),
        "directional_accuracy": float(np.mean(dir_scores)) if dir_scores else 0.5,
        "quantile_coverage_80pct": float(np.mean(coverage_scores)) if coverage_scores else float("nan"),
        "n_rounds": len(mae_scores),
    }
```

- [ ] **Step 4: Implement model/train.py**

```python
# python_service/model/train.py
import numpy as np
import pandas as pd
import joblib
import lightgbm as lgb
from pathlib import Path
from config import MODEL_DIR, SYMBOL_TO_BINANCE, MIN_TRAINING_SAMPLES

# Features used by the model — must match what features/ modules produce
FEATURE_COLS = [
    "rsi_14", "macd", "macd_signal", "macd_diff",
    "bb_width", "bb_pct", "atr_14",
    "ema_9", "ema_21", "ema_50",
    "return_1", "return_4", "return_24",
    "volatility_24h", "volume_zscore",
    "stoch_k", "stoch_d",
    "price_to_ema_21", "price_to_ema_50",
    "sentiment_1h", "sentiment_24h",
    "news_volume_1h", "sentiment_momentum_1h",
]

HORIZONS = {
    "1h": 1,    # predict 1 candle ahead (hourly data)
    "24h": 24,  # predict 24 candles ahead
    "7d": 168,  # predict 168 candles ahead
}

try:
    import torch
    _USE_GPU = torch.cuda.is_available()
except ImportError:
    _USE_GPU = False


def _lgb_params(alpha: float) -> dict:
    return {
        "objective": "quantile",
        "alpha": alpha,
        "learning_rate": 0.05,
        "num_leaves": 63,
        "max_depth": 6,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "min_child_samples": 20,
        "n_jobs": -1,
        "verbosity": -1,
        "device": "cuda" if _USE_GPU else "cpu",
    }


def build_training_dataset(
    df: pd.DataFrame, horizon: str
) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    """
    Extract feature matrix X and target series for the given horizon.
    Target = future return over `shift` periods.
    """
    shift = HORIZONS[horizon]
    available = [c for c in FEATURE_COLS if c in df.columns]
    X = df[available].copy()
    y = df["close"].pct_change(-shift).shift(0)  # forward return
    # Align and drop NaN
    mask = y.notna() & X.notna().all(axis=1)
    return X[mask], {horizon: y[mask]}


def train_quantile_models(
    X: pd.DataFrame,
    y: pd.Series,
    n_estimators: int = 500,
) -> dict[str, lgb.LGBMRegressor]:
    """Train P10, P50, P90 LightGBM models for one horizon."""
    models = {}
    for label, alpha in [("p10", 0.1), ("p50", 0.5), ("p90", 0.9)]:
        m = lgb.LGBMRegressor(n_estimators=n_estimators, **_lgb_params(alpha))
        m.fit(X, y, callbacks=[lgb.early_stopping(50, verbose=False),
                                lgb.log_evaluation(-1)])
        models[label] = m
    return models


def train_all_horizons(df: pd.DataFrame) -> dict:
    """
    Train 9 models (3 horizons × 3 quantiles) on the provided feature DataFrame.
    Returns {horizon: {p10, p50, p90}} dict.
    """
    if len(df) < MIN_TRAINING_SAMPLES:
        raise ValueError(f"Need at least {MIN_TRAINING_SAMPLES} samples, got {len(df)}")
    results = {}
    for horizon in HORIZONS:
        X, y_dict = build_training_dataset(df, horizon)
        if len(X) < MIN_TRAINING_SAMPLES:
            continue
        results[horizon] = train_quantile_models(X, y_dict[horizon])
    return results


def save_models(models: dict, symbol: str) -> Path:
    """Save trained models for a symbol to disk."""
    path = MODEL_DIR / f"{symbol.upper()}_models.pkl"
    joblib.dump(models, path)
    return path


def load_models(symbol: str) -> dict | None:
    """Load models from disk. Returns None if not found."""
    path = MODEL_DIR / f"{symbol.upper()}_models.pkl"
    if not path.exists():
        return None
    return joblib.load(path)


def models_exist(symbol: str) -> bool:
    return (MODEL_DIR / f"{symbol.upper()}_models.pkl").exists()
```

- [ ] **Step 5: Run tests — expect PASS**

```bash
pytest tests/test_model.py -v
```

Expected: 5 passed

- [ ] **Step 6: Commit**

```bash
git add python_service/model/train.py python_service/model/evaluate.py \
        python_service/tests/test_model.py
git commit -m "feat: add LightGBM training pipeline with walk-forward backtesting"
```

---

## Task 6: Prediction Service + Data Assembly

**Files:**
- Create: `python_service/model/predict.py`

- [ ] **Step 1: Write failing tests (add to test_model.py)**

```python
# Append to python_service/tests/test_model.py

from model.predict import (
    assemble_features_for_inference,
    run_prediction,
    compute_confidence,
)


def test_compute_confidence_returns_between_0_and_1():
    score = compute_confidence(
        p10=40000, p50=44000, p90=48000,
        feature_freshness_seconds=60,
        n_training_samples=1000,
        ohlc_gaps=0,
    )
    assert 0.0 <= score <= 1.0


def test_compute_confidence_degrades_with_stale_features():
    fresh = compute_confidence(40000, 44000, 48000, 60, 1000, 0)
    stale = compute_confidence(40000, 44000, 48000, 7200, 1000, 0)
    assert fresh > stale


def test_run_prediction_shape(tmp_path, monkeypatch):
    """run_prediction must return P10/P50/P90 for all 3 horizons."""
    import numpy as np
    df = make_df(500)  # reuses helper from above
    from model.train import train_all_horizons, save_models, MODEL_DIR
    monkeypatch.setattr("model.train.MODEL_DIR", tmp_path)
    monkeypatch.setattr("model.predict.MODEL_DIR", tmp_path)
    models = train_all_horizons(df)
    save_models(models, "BTC")
    features = {col: np.random.randn() for col in FEATURE_COLS}
    current_price = 43000.0
    result = run_prediction("BTC", features, current_price)
    assert "1h" in result
    assert "p10" in result["1h"]
    assert "p50" in result["1h"]
    assert "p90" in result["1h"]
    assert result["1h"]["p10"] < result["1h"]["p90"]
```

- [ ] **Step 2: Run — expect FAIL**

```bash
pytest tests/test_model.py::test_compute_confidence_returns_between_0_and_1 -v
```

- [ ] **Step 3: Implement model/predict.py**

```python
# python_service/model/predict.py
import time
import numpy as np
import pandas as pd
from model.train import load_models, FEATURE_COLS, HORIZONS


def compute_confidence(
    p10: float,
    p50: float,
    p90: float,
    feature_freshness_seconds: float,
    n_training_samples: int,
    ohlc_gaps: int,
) -> float:
    """Composite confidence score in [0, 1]."""
    # Spread: tight spread = more confident
    spread = abs(p90 - p10)
    mid = abs(p50) + 1e-8
    spread_score = max(0.0, 1.0 - spread / (mid * 0.5))

    # Freshness: penalise stale features (0 at 2 hours old)
    freshness_score = max(0.0, 1.0 - feature_freshness_seconds / 7200)

    # Training data size: full score at 1000+ samples
    data_score = min(1.0, n_training_samples / 1000)

    # Gap penalty: each gap costs 10% confidence
    gap_score = max(0.0, 1.0 - ohlc_gaps * 0.1)

    return round(
        0.4 * spread_score + 0.3 * freshness_score +
        0.2 * data_score + 0.1 * gap_score,
        3,
    )


def compute_regime_familiarity(
    current_features: np.ndarray, training_features: np.ndarray
) -> float:
    """
    How similar are current conditions to the training distribution?
    Uses average distance to 5 nearest training points in normalised feature space.
    """
    from sklearn.preprocessing import StandardScaler
    from sklearn.neighbors import NearestNeighbors

    if len(training_features) < 10:
        return 0.5
    try:
        scaler = StandardScaler()
        train_scaled = scaler.fit_transform(training_features)
        cur_scaled = scaler.transform(current_features.reshape(1, -1))
        nbrs = NearestNeighbors(n_neighbors=min(5, len(train_scaled))).fit(train_scaled)
        distances, _ = nbrs.kneighbors(cur_scaled)
        return round(max(0.0, 1.0 - float(distances.mean()) / 10), 3)
    except Exception:
        return 0.5


def run_prediction(
    symbol: str,
    features: dict[str, float],
    current_price: float,
    feature_freshness_seconds: float = 0.0,
    n_training_samples: int = 500,
    ohlc_gaps: int = 0,
) -> dict:
    """
    Load persisted models for symbol and return quantile predictions
    for all three horizons.
    Returns {horizon: {p10, p50, p90, direction, direction_confidence}}.
    """
    models_by_horizon = load_models(symbol)
    if models_by_horizon is None:
        raise FileNotFoundError(f"No trained model found for {symbol}")

    available_cols = [c for c in FEATURE_COLS if c in features]
    X = np.array([[features[c] for c in available_cols]])
    feature_df = pd.DataFrame(X, columns=available_cols)

    predictions = {}
    for horizon, horizon_models in models_by_horizon.items():
        p10_ret = float(horizon_models["p10"].predict(feature_df)[0])
        p50_ret = float(horizon_models["p50"].predict(feature_df)[0])
        p90_ret = float(horizon_models["p90"].predict(feature_df)[0])

        # Convert returns to prices
        p10_price = round(current_price * (1 + p10_ret), 2)
        p50_price = round(current_price * (1 + p50_ret), 2)
        p90_price = round(current_price * (1 + p90_ret), 2)

        # Ensure p10 ≤ p50 ≤ p90 regardless of model output ordering
        lo, mid, hi = sorted([p10_price, p50_price, p90_price])

        direction = "up" if mid > current_price else "down"
        # Direction confidence: magnitude of predicted return relative to spread
        spread = abs(hi - lo) + 1e-8
        dir_conf = round(min(0.95, 0.5 + abs(mid - current_price) / spread * 0.45), 3)

        confidence = compute_confidence(
            lo, mid, hi, feature_freshness_seconds, n_training_samples, ohlc_gaps
        )

        predictions[horizon] = {
            "p10": lo,
            "p50": mid,
            "p90": hi,
            "direction": direction,
            "direction_confidence": dir_conf,
            "confidence": confidence,
        }

    return predictions
```

- [ ] **Step 4: Run tests — expect PASS**

```bash
pytest tests/test_model.py -v
```

Expected: all pass (including the 3 new tests)

- [ ] **Step 5: Commit**

```bash
git add python_service/model/predict.py python_service/tests/test_model.py
git commit -m "feat: add prediction service with quantile outputs and confidence scores"
```

---

## Task 7: /predict Endpoint

**Files:**
- Modify: `python_service/main.py`
- Create: `python_service/tests/test_endpoints.py`

- [ ] **Step 1: Write failing endpoint tests**

```python
# python_service/tests/test_endpoints.py
import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock


@pytest.fixture
def client():
    from main import app
    return TestClient(app)


def test_predict_model_not_ready(client):
    with patch("main.predict_price", side_effect=FileNotFoundError("no model")):
        resp = client.post("/predict", json={"symbol": "BTC"})
    assert resp.status_code == 503
    body = resp.json()
    assert body["code"] == "MODEL_NOT_READY"


def test_predict_unknown_symbol(client):
    resp = client.post("/predict", json={"symbol": "FAKECOIN999"})
    # Unknown symbol not in SYMBOL_TO_ID
    assert resp.status_code == 404
    assert resp.json()["code"] == "SYMBOL_NOT_FOUND"


def test_predict_returns_three_horizons(client):
    mock_result = {
        "1h":  {"p10": 42000, "p50": 43000, "p90": 44000, "direction": "up", "direction_confidence": 0.6, "confidence": 0.7},
        "24h": {"p10": 41000, "p50": 44000, "p90": 47000, "direction": "up", "direction_confidence": 0.55, "confidence": 0.65},
        "7d":  {"p10": 38000, "p50": 45000, "p90": 52000, "direction": "up", "direction_confidence": 0.52, "confidence": 0.6},
    }
    with patch("main.predict_price", return_value=mock_result):
        with patch("main.get_current_price", return_value=43000.0):
            resp = client.post("/predict", json={"symbol": "BTC"})
    assert resp.status_code == 200
    body = resp.json()
    assert "predictions" in body
    assert "1h" in body["predictions"]
    assert "p10" in body["predictions"]["1h"]
    assert "confidence" in body


def test_aggregate_returns_global_stats(client):
    with patch("main.get_aggregate", return_value={"global": {"btc_dominance_pct": 52.3}}):
        resp = client.get("/aggregate")
    assert resp.status_code == 200
    assert "global" in resp.json()
```

- [ ] **Step 2: Run — expect FAIL**

```bash
pytest tests/test_endpoints.py -v
```

- [ ] **Step 3: Rewrite main.py**

```python
# python_service/main.py
import asyncio
import time
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from config import SYMBOL_TO_ID

# ── service imports (wired in later tasks) ──────────────────────────────────
from services.aggregate import get_aggregate
from services.scrape import scrape_page
from services.blockchain import get_balance
from services.risk import calculate_risk

import uuid

# ── request / response models ────────────────────────────────────────────────
class SymbolRequest(BaseModel):
    symbol: str

class UrlRequest(BaseModel):
    url: str

class BlockchainRequest(BaseModel):
    address: str

class RiskRequest(BaseModel):
    symbol: str
    data: list[float] | None = None


# ── error helpers ─────────────────────────────────────────────────────────────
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


# ── prediction helpers (lazy imports avoid circular deps) ─────────────────────
async def get_current_price(symbol: str) -> float:
    from data.coingecko import get_market_data
    data = await get_market_data(per_page=250)
    coin_id = SYMBOL_TO_ID[symbol.upper()]
    for coin in data:
        if coin["id"] == coin_id:
            return float(coin["current_price"])
    raise ValueError(f"Price not found for {symbol}")


async def predict_price(symbol: str) -> dict:
    """Assemble features and run inference. Trains on first call if needed."""
    import pandas as pd
    import numpy as np
    from data.binance import get_klines_full, klines_to_dataframe
    from data.cryptopanic import get_posts
    from features.technical import compute_technical_features
    from features.sentiment import compute_sentiment_features
    from model.train import (
        train_all_horizons, save_models, models_exist, FEATURE_COLS
    )
    from model.predict import run_prediction

    sym = symbol.upper()
    binance_pair = __import__("config").SYMBOL_TO_BINANCE.get(sym)
    if not binance_pair:
        raise KeyError(sym)

    # Fetch + build features
    klines = await get_klines_full(binance_pair, interval="1h", days=90)
    df = klines_to_dataframe(klines)
    df = compute_technical_features(df)

    # Attach sentiment (best-effort)
    posts = await get_posts(sym)
    sent_df = compute_sentiment_features(posts)
    for col in sent_df.columns:
        df[col] = sent_df[col].iloc[0]

    df["coin_id"] = sym
    df["close_orig"] = df["close"]

    # Train if not already trained
    if not models_exist(sym):
        models = train_all_horizons(df)
        save_models(models, sym)

    # Use latest row for inference
    latest = df.iloc[-1]
    features = {col: float(latest[col]) for col in FEATURE_COLS if col in latest.index}
    current_price = float(latest["close"])
    n_samples = len(df)
    return run_prediction(sym, features, current_price, n_training_samples=n_samples)


# ── startup: pre-train BTC/ETH in background ─────────────────────────────────
async def _warmup():
    for sym in ["BTC", "ETH"]:
        try:
            await predict_price(sym)
        except Exception:
            pass  # warmup is best-effort


@asynccontextmanager
async def lifespan(app: FastAPI):
    asyncio.create_task(_warmup())
    yield


app = FastAPI(title="Crypto Prediction Service", lifespan=lifespan)


# ── endpoints ─────────────────────────────────────────────────────────────────
@app.post("/predict")
async def predict(req: SymbolRequest):
    sym = req.symbol.upper()
    if sym not in SYMBOL_TO_ID:
        return error(404, "SYMBOL_NOT_FOUND", f"Unknown symbol: {sym}")
    try:
        predictions = await predict_price(sym)
        current_price = await get_current_price(sym)
    except FileNotFoundError as e:
        return error(503, "MODEL_NOT_READY",
                     "Model not yet trained. Retry in ~60 seconds.",
                     "Run POST /model/train to trigger training manually.")
    except Exception as e:
        return error(500, "INTERNAL_ERROR", "Prediction failed", str(e))

    return {
        "symbol": sym,
        "current_price": current_price,
        "predictions": predictions,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


@app.get("/aggregate")
async def aggregate():
    try:
        return await get_aggregate()
    except Exception as e:
        return error(502, "UPSTREAM_FETCH_FAILED", "Aggregate data fetch failed", str(e))


@app.post("/scrape")
async def scrape(req: UrlRequest):
    try:
        return await scrape_page(req.url)
    except ValueError as e:
        return error(422, "UNSUPPORTED_CONTENT_TYPE", str(e))
    except Exception as e:
        return error(502, "UPSTREAM_FETCH_FAILED", "Scrape failed", str(e))


@app.post("/blockchain/balance")
async def balance(req: BlockchainRequest):
    try:
        return await get_balance(req.address)
    except Exception as e:
        return error(500, "INTERNAL_ERROR", "Balance lookup failed", str(e))


@app.post("/risk")
async def risk(req: RiskRequest):
    if req.data is not None and len(req.data) < 30:
        return error(422, "INSUFFICIENT_DATA",
                     "Minimum 30 data points required for VaR calculation",
                     f"Received {len(req.data)} points")
    try:
        return await calculate_risk(req.symbol, req.data)
    except Exception as e:
        return error(500, "INTERNAL_ERROR", "Risk calculation failed", str(e))
```

- [ ] **Step 4: Run tests — expect PASS**

```bash
pytest tests/test_endpoints.py -v
```

Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add python_service/main.py python_service/tests/test_endpoints.py
git commit -m "feat: wire /predict endpoint with real model and structured error responses"
```

---

## Task 8: /aggregate + /scrape Services

**Files:**
- Create: `python_service/services/aggregate.py`
- Create: `python_service/services/scrape.py`
- Create: `python_service/tests/test_services.py`

- [ ] **Step 1: Write failing tests**

```python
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
        # Mock a PDF response
        import respx as rx
        with rx.mock:
            rx.get("https://example.com/file.pdf").mock(
                return_value=httpx.Response(200, content=b"%PDF-1.4", headers={"content-type": "application/pdf"})
            )
            await scrape_page("https://example.com/file.pdf")
```

- [ ] **Step 2: Run — expect FAIL**

```bash
pytest tests/test_services.py::test_get_aggregate_structure \
       tests/test_services.py::test_scrape_page_extracts_title -v
```

- [ ] **Step 3: Implement services/aggregate.py**

```python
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
        {"symbol": c["symbol"].upper(), "name": c["id"],
         "change_pct": round(c["price_change_percentage_24h"], 2),
         "price": c["current_price"]}
        for c in sorted_24h[:5]
    ]
    losers = [
        {"symbol": c["symbol"].upper(), "name": c["id"],
         "change_pct": round(c["price_change_percentage_24h"], 2),
         "price": c["current_price"]}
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
            {"symbol": c["symbol"].upper(), "volume_usd": round(c.get("total_volume", 0))}
            for c in volume_leaders
        ],
    }
```

- [ ] **Step 4: Implement services/scrape.py**

```python
# python_service/services/scrape.py
import re
import httpx
import trafilatura
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.text_rank import TextRankSummarizer

_vader = SentimentIntensityAnalyzer()

# Known coin symbols/names for mention detection
_COIN_PATTERNS = re.compile(
    r"\b(BTC|ETH|THETA|TFUEL|BNB|SOL|ADA|DOT|MATIC|AVAX|"
    r"Bitcoin|Ethereum|Solana|Cardano|Avalanche)\b",
    re.IGNORECASE,
)

_SYMBOL_MAP = {
    "bitcoin": "BTC", "ethereum": "ETH", "theta": "THETA",
    "tfuel": "TFUEL", "bnb": "BNB", "solana": "SOL",
    "cardano": "ADA", "polkadot": "DOT", "matic": "MATIC",
    "polygon": "MATIC", "avalanche": "AVAX",
}


def _extract_coins(text: str) -> list[str]:
    found = set()
    for match in _COIN_PATTERNS.findall(text):
        sym = _SYMBOL_MAP.get(match.lower(), match.upper())
        found.add(sym)
    return sorted(found)


def _summarize(text: str, sentence_count: int = 3) -> str | None:
    if len(text.split()) < 50:
        return None
    try:
        parser = PlaintextParser.from_string(text, Tokenizer("english"))
        summarizer = TextRankSummarizer()
        sentences = summarizer(parser.document, sentence_count)
        return " ".join(str(s) for s in sentences)
    except Exception:
        return None


async def scrape_page(url: str) -> dict:
    async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
        resp = await client.get(url, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()

    content_type = resp.headers.get("content-type", "")
    if "text/html" not in content_type and "text/plain" not in content_type:
        raise ValueError(f"UNSUPPORTED_CONTENT_TYPE: {content_type}")

    html = resp.text
    # trafilatura extracts main article text
    text = trafilatura.extract(html, include_comments=False, include_tables=False) or ""
    title = trafilatura.extract_metadata(html)
    title_str = title.title if title and title.title else ""
    published_at = title.date if title and title.date else None

    full_text = f"{title_str} {text}"
    sentiment = _vader.polarity_scores(full_text)
    sentiment_score = round(sentiment["compound"], 4)  # in [-1, 1]

    if sentiment_score > 0.2:
        sentiment_label = "Bullish"
    elif sentiment_score < -0.2:
        sentiment_label = "Bearish"
    else:
        sentiment_label = "Neutral"

    return {
        "url": url,
        "title": title_str or None,
        "published_at": published_at,
        "coin_mentions": _extract_coins(full_text),
        "sentiment_score": sentiment_score,
        "sentiment_label": sentiment_label,
        "word_count": len(text.split()),
        "summary": _summarize(text),
        "scrape_method": "trafilatura",
    }
```

- [ ] **Step 5: Run tests — expect PASS**

```bash
pytest tests/test_services.py -v
```

Expected: 3 passed

- [ ] **Step 6: Commit**

```bash
git add python_service/services/aggregate.py python_service/services/scrape.py \
        python_service/tests/test_services.py
git commit -m "feat: implement /aggregate and /scrape with real data and VADER sentiment"
```

---

## Task 9: /blockchain/balance + /risk Services

**Files:**
- Create: `python_service/services/blockchain.py`
- Create: `python_service/services/risk.py`
- Delete: `python_service/blockchain.py` (old stub)
- Delete: `python_service/risk_analysis.py` (old stub)

- [ ] **Step 1: Write failing tests (append to test_services.py)**

```python
# Append to python_service/tests/test_services.py

from services.blockchain import get_balance
from services.risk import calculate_risk


@pytest.mark.asyncio
async def test_blockchain_balance_invalid_address():
    result = await get_balance("not-an-address")
    # Should return partial result with error flag, not raise
    assert "chains" in result
    for chain_data in result["chains"].values():
        assert chain_data["status"] in ("ok", "unavailable")


@pytest.mark.asyncio
async def test_blockchain_balance_always_returns_200_shape():
    result = await get_balance("0x0000000000000000000000000000000000000000")
    assert "address" in result
    assert "chains" in result
    assert "total_balance_usd" in result
    assert "flags" in result


@pytest.mark.asyncio
async def test_risk_requires_30_points():
    # test via main.py endpoint — already tested, but service-level check:
    result = await calculate_risk("BTC", [100.0] * 5)
    # Service should raise ValueError for insufficient data
    # (main.py catches it at the endpoint level; here we expect it to propagate)
    # Actually service returns error dict with code
    assert result.get("code") == "INSUFFICIENT_DATA"


@pytest.mark.asyncio
async def test_risk_with_sufficient_data():
    import numpy as np
    prices = list(40000 + np.cumsum(np.random.randn(90) * 200))
    result = await calculate_risk("BTC", prices)
    assert "risk_score" in result
    assert "components" in result
    assert 0.0 <= result["risk_score"] <= 1.0
    assert "volatility_30d" in result["components"]
    assert "max_drawdown_30d" in result["components"]
    assert "value_at_risk_95" in result["components"]
```

- [ ] **Step 2: Run — expect FAIL**

```bash
pytest tests/test_services.py::test_blockchain_balance_always_returns_200_shape \
       tests/test_services.py::test_risk_with_sufficient_data -v
```

- [ ] **Step 3: Implement services/blockchain.py**

```python
# python_service/services/blockchain.py
import asyncio
from web3 import Web3
from config import RPC_ENDPOINTS

# Native token symbols per chain
_CHAIN_META = {
    "ethereum": {"symbol": "ETH", "decimals": 18},
    "bsc":      {"symbol": "BNB", "decimals": 18},
    "theta":    {"symbol": "THETA", "decimals": 18},
}

# Approximate USD prices (fetched at runtime ideally; hardcoded as fallback)
_FALLBACK_PRICES = {"ETH": 2800.0, "BNB": 580.0, "THETA": 1.2}


async def _get_balance_for_chain(
    chain: str, address: str
) -> dict:
    rpc_url = RPC_ENDPOINTS.get(chain)
    if not rpc_url:
        return {"balance_native": None, "native_symbol": _CHAIN_META[chain]["symbol"],
                "balance_usd": None, "status": "unavailable"}
    try:
        # Run in thread pool — web3 is sync
        loop = asyncio.get_event_loop()
        result = await asyncio.wait_for(
            loop.run_in_executor(None, _fetch_balance_sync, rpc_url, chain, address),
            timeout=5.0,
        )
        return result
    except Exception:
        return {"balance_native": None, "native_symbol": _CHAIN_META[chain]["symbol"],
                "balance_usd": None, "status": "unavailable"}


def _fetch_balance_sync(rpc_url: str, chain: str, address: str) -> dict:
    meta = _CHAIN_META[chain]
    w3 = Web3(Web3.HTTPProvider(rpc_url, request_kwargs={"timeout": 5}))
    # Normalise address
    try:
        checksum = Web3.to_checksum_address(address)
    except Exception:
        raise ValueError(f"Invalid address: {address}")
    balance_wei = w3.eth.get_balance(checksum)
    balance_native = balance_wei / (10 ** meta["decimals"])
    price_usd = _FALLBACK_PRICES.get(meta["symbol"], 1.0)
    balance_usd = round(balance_native * price_usd, 2)
    return {
        "balance_native": round(balance_native, 6),
        "native_symbol": meta["symbol"],
        "balance_usd": balance_usd,
        "status": "ok",
    }


async def get_balance(address: str) -> dict:
    tasks = {chain: _get_balance_for_chain(chain, address) for chain in _CHAIN_META}
    results = await asyncio.gather(*tasks.values(), return_exceptions=False)
    chains = dict(zip(tasks.keys(), results))

    flags = [
        f"{chain.upper()}_RPC_UNAVAILABLE"
        for chain, data in chains.items()
        if data["status"] == "unavailable"
    ]

    total = sum(
        data["balance_usd"] for data in chains.values()
        if data["balance_usd"] is not None
    )

    return {
        "address": address,
        "chains": chains,
        "total_balance_usd": round(total, 2),
        "flags": flags,
    }
```

- [ ] **Step 4: Implement services/risk.py**

```python
# python_service/services/risk.py
import numpy as np
from data.coingecko import get_market_chart
from data.cryptopanic import get_posts, score_post
from config import SYMBOL_TO_ID


def _volatility(returns: np.ndarray) -> float:
    return float(np.std(returns) * np.sqrt(365 * 24))  # annualised hourly vol


def _max_drawdown(prices: np.ndarray) -> float:
    peak = prices[0]
    max_dd = 0.0
    for p in prices:
        if p > peak:
            peak = p
        dd = (peak - p) / peak
        if dd > max_dd:
            max_dd = dd
    return round(-max_dd, 4)  # negative = drawdown


def _var_95(returns: np.ndarray) -> float:
    return float(np.percentile(returns, 5))  # 5th percentile of returns


async def calculate_risk(symbol: str, data: list[float] | None) -> dict:
    sym = symbol.upper()

    # Resolve price series
    if data is not None and len(data) < 30:
        return {"code": "INSUFFICIENT_DATA",
                "error": "Minimum 30 data points required",
                "details": f"Got {len(data)}"}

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
    returns = np.diff(prices) / prices[:-1]

    vol = round(_volatility(returns), 4)
    drawdown = _max_drawdown(prices)
    var95 = round(_var_95(returns), 4)

    # Sentiment risk (0=low, 1=high)
    posts = await get_posts(sym)
    if posts:
        avg_sentiment = sum(score_post(p) for p in posts[-20:]) / min(20, len(posts))
        # Negative sentiment = higher risk
        sentiment_risk = round(max(0.0, min(1.0, 0.5 - avg_sentiment * 0.5)), 3)
    else:
        sentiment_risk = 0.5

    # Liquidity risk proxy: high vol + large drawdown = higher risk
    liquidity_risk = round(min(1.0, abs(drawdown) + vol * 0.1), 3)

    # Composite risk score (weighted)
    vol_norm = min(1.0, vol)
    dd_norm = min(1.0, abs(drawdown))
    var_norm = min(1.0, abs(var95) * 10)
    risk_score = round(
        0.35 * vol_norm + 0.25 * dd_norm + 0.20 * var_norm +
        0.10 * sentiment_risk + 0.10 * liquidity_risk,
        3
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
            "volatility_annualised": vol,
            "max_drawdown_30d": drawdown,
            "value_at_risk_95": var95,
            "sentiment_risk": sentiment_risk,
            "liquidity_risk": liquidity_risk,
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
```

- [ ] **Step 5: Delete old stubs**

```bash
cd python_service
rm blockchain.py risk_analysis.py data_processing.py ml_model.py
```

- [ ] **Step 6: Run all service tests — expect PASS**

```bash
pytest tests/test_services.py -v
```

Expected: all pass (some blockchain tests may show "unavailable" — that's correct behaviour with no live RPC)

- [ ] **Step 7: Commit**

```bash
git add python_service/services/blockchain.py python_service/services/risk.py \
        python_service/tests/test_services.py
git rm python_service/blockchain.py python_service/risk_analysis.py \
       python_service/data_processing.py python_service/ml_model.py
git commit -m "feat: implement /blockchain/balance and /risk with real multi-chain and multi-factor logic"
```

---

## Task 10: Redis Cache + Dockerfile + docker-compose

**Files:**
- Create: `python_service/cache.py`
- Create: `python_service/Dockerfile`
- Create: `docker-compose.yml` (repo root)
- Create: `.env.example` (repo root)

- [ ] **Step 1: Implement cache.py**

```python
# python_service/cache.py
import json
import logging
from typing import Any
from config import REDIS_URL, PREDICTION_CACHE_TTL

try:
    import redis.asyncio as aioredis
    _redis_client = aioredis.from_url(REDIS_URL, decode_responses=True)
    _redis_available = True
except Exception:
    _redis_client = None
    _redis_available = False

logger = logging.getLogger(__name__)


async def cache_get(key: str) -> Any | None:
    if not _redis_available:
        return None
    try:
        val = await _redis_client.get(key)
        return json.loads(val) if val else None
    except Exception as e:
        logger.warning(f"Redis get failed: {e}")
        return None


async def cache_set(key: str, value: Any, ttl: int = PREDICTION_CACHE_TTL) -> None:
    if not _redis_available:
        return
    try:
        await _redis_client.setex(key, ttl, json.dumps(value))
    except Exception as e:
        logger.warning(f"Redis set failed: {e}")


async def cache_ping() -> bool:
    if not _redis_available:
        return False
    try:
        await _redis_client.ping()
        return True
    except Exception:
        return False
```

- [ ] **Step 2: Wire cache into /predict in main.py**

In `main.py`, update the `predict` endpoint to use cache:

```python
# In predict() endpoint, after the SYMBOL_NOT_FOUND check, add:
from cache import cache_get, cache_set

cache_key = f"predict:{sym}"
cached = await cache_get(cache_key)
if cached:
    return cached

# ... (existing prediction logic) ...

response = {
    "symbol": sym,
    "current_price": current_price,
    "predictions": predictions,
    "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
}
await cache_set(cache_key, response)
return response
```

- [ ] **Step 3: Create Dockerfile**

```dockerfile
# python_service/Dockerfile
FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential libgomp1 && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && \
    python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"

COPY . .

RUN mkdir -p model_artifacts

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

- [ ] **Step 4: Create docker-compose.yml in repo root**

```yaml
# docker-compose.yml
version: "3.9"

services:
  redis:
    image: redis:7-alpine
    ports:
      - "6379:6379"
    healthcheck:
      test: ["CMD", "redis-cli", "ping"]
      interval: 5s
      timeout: 3s
      retries: 5

  python-service:
    build:
      context: ./python_service
      dockerfile: Dockerfile
    ports:
      - "8000:8000"
    env_file:
      - .env
    environment:
      - REDIS_URL=redis://redis:6379
    depends_on:
      redis:
        condition: service_healthy
    volumes:
      - model-artifacts:/app/model_artifacts

volumes:
  model-artifacts:
```

- [ ] **Step 5: Create .env.example**

```bash
# .env.example
# CryptoPanic free API key (register at https://cryptopanic.com/developers/api/)
CRYPTOPANIC_API_KEY=

# Redis (leave empty to use default localhost)
REDIS_URL=redis://localhost:6379
```

- [ ] **Step 6: Run full test suite**

```bash
cd python_service
pytest tests/ -v --tb=short
```

Expected: all tests pass.

- [ ] **Step 7: Commit**

```bash
git add python_service/cache.py python_service/main.py python_service/Dockerfile \
        docker-compose.yml .env.example
git commit -m "feat: add Redis cache with graceful fallback, Dockerfile, docker-compose"
```

---

## Task 11: Smoke Test — Full System Running

This task verifies the whole service works end-to-end with live APIs.

- [ ] **Step 1: Start Redis locally (or skip if no Redis)**

```bash
docker run -d -p 6379:6379 redis:7-alpine
```

- [ ] **Step 2: Start the FastAPI service**

```bash
cd python_service
cp ../.env.example .env   # add CRYPTOPANIC_API_KEY if you have one
uvicorn main:app --reload --port 8000
```

Expected: server starts, background warmup begins for BTC and ETH.

- [ ] **Step 3: Test /aggregate (no model needed)**

```bash
curl http://localhost:8000/aggregate
```

Expected: JSON with `global.btc_dominance_pct`, `top_movers_24h.gainers`, etc.

- [ ] **Step 4: Test /scrape**

```bash
curl -X POST http://localhost:8000/scrape \
  -H "Content-Type: application/json" \
  -d '{"url": "https://cointelegraph.com"}'
```

Expected: JSON with `sentiment_score`, `coin_mentions`, `word_count`.

- [ ] **Step 5: Test /blockchain/balance**

```bash
curl -X POST http://localhost:8000/blockchain/balance \
  -H "Content-Type: application/json" \
  -d '{"address": "0xd8dA6BF26964aF9D7eEd9e03E53415D37aA96045"}'
```

Expected: JSON with `chains.ethereum.balance_native`, total_balance_usd. Some chains may show `status: unavailable` — correct behaviour.

- [ ] **Step 6: Test /risk**

```bash
curl -X POST http://localhost:8000/risk \
  -H "Content-Type: application/json" \
  -d '{"symbol": "BTC"}'
```

Expected: JSON with `risk_score`, `risk_label`, `components`.

- [ ] **Step 7: Wait ~2 min for warmup, then test /predict**

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"symbol": "BTC"}'
```

Expected: JSON with `predictions.1h.p10`, `predictions.1h.p50`, `predictions.1h.p90`.

- [ ] **Step 8: Final commit with services/__init__.py**

```bash
git add python_service/services/__init__.py
git commit -m "feat: core python service complete — all 5 endpoints with real data and LightGBM predictions"
```

---

## Self-Review Checklist

**Spec coverage:**

| Spec requirement | Task that covers it |
|---|---|
| Multi-horizon predictions (1h, 24h, 7d) | Task 5 (training), Task 7 (/predict endpoint) |
| Quantile outputs P10/P50/P90 | Task 5 (train.py quantile models), Task 6 (predict.py) |
| Confidence score + data quality flags | Task 6 (compute_confidence, regime_familiarity) |
| CoinGecko rate limiting (8/min, backoff) | Task 2 (coingecko.py RateLimiter) |
| Binance public REST (no key) | Task 3 (binance.py) |
| CryptoPanic sentiment | Task 3 (cryptopanic.py), Task 4 (sentiment.py) |
| Technical features (RSI, MACD, BB, ATR, etc.) | Task 4 (technical.py) |
| LightGBM with GPU fallback | Task 5 (train.py _USE_GPU check) |
| Walk-forward backtesting | Task 5 (evaluate.py) |
| /aggregate with real cross-coin stats | Task 8 (aggregate.py) |
| /scrape with trafilatura + VADER + sumy | Task 8 (scrape.py) |
| /blockchain/balance multi-chain free RPCs | Task 9 (blockchain.py) |
| /risk multi-factor score | Task 9 (risk.py) |
| Standard error envelope | Task 7 (main.py error() helper) |
| MODEL_NOT_READY on cold start | Task 7 (predict endpoint FileNotFoundError handler) |
| Redis caching (graceful fallback) | Task 10 (cache.py) |
| Dockerfile + docker-compose | Task 10 |

**Placeholder scan:** No TBDs, no "similar to Task N", no "add error handling" without showing how.

**Type consistency:** `FEATURE_COLS` defined in `model/train.py`, imported in `model/predict.py` — consistent. `score_post` and `post_age_hours` defined in `data/cryptopanic.py`, imported in `features/sentiment.py` and `services/risk.py` — consistent.
