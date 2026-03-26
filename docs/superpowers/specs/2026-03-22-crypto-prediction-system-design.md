# Production-Grade Crypto Price Prediction System
### System Design Document
**Date:** 2026-03-22
**Project:** CryptoSkope — Python Service
**Author:** System Design Session
**Stack:** 100% Free & Open Source

---

## Table of Contents

1. [What We Are Building](#1-what-we-are-building)
2. [Why This Is Hard](#2-why-this-is-hard)
3. [Architecture Overview](#3-architecture-overview)
4. [Layer 1 — Data Sources](#4-layer-1--data-sources)
5. [Layer 2 — Data Ingestion](#5-layer-2--data-ingestion)
6. [Layer 3 — Raw Storage](#6-layer-3--raw-storage)
7. [Layer 4 — Data Validation](#7-layer-4--data-validation)
8. [Layer 5 — Feature Engineering](#8-layer-5--feature-engineering)
9. [Layer 6 — Feature Store](#9-layer-6--feature-store)
10. [Layer 7 — Model Training Pipeline](#10-layer-7--model-training-pipeline)
11. [Layer 8 — Model Registry](#11-layer-8--model-registry)
12. [Layer 9 — Serving Layer](#12-layer-9--serving-layer)
13. [Layer 10 — Monitoring & Observability](#13-layer-10--monitoring--observability)
14. [Layer 11 — Feedback Loop & Auto-Retraining](#14-layer-11--feedback-loop--auto-retraining)
15. [Infrastructure — Docker Compose](#15-infrastructure--docker-compose)
16. [API Endpoints](#16-api-endpoints)
17. [Prediction Horizons & Accuracy Expectations](#17-prediction-horizons--accuracy-expectations)
18. [Technology Stack Summary](#18-technology-stack-summary)
19. [What Makes This Stand Out](#19-what-makes-this-stand-out)

---

## 1. What We Are Building

We are building a **production-grade machine learning system** that predicts cryptocurrency prices at three time horizons simultaneously:

- **1 hour ahead** — useful for short-term traders
- **24 hours ahead** — the most commonly benchmarked horizon
- **7 days ahead** — useful for medium-term portfolio decisions

But we are not just building a model. We are building the **entire system around the model** — the part that most ML engineers skip, and the part that determines whether a model survives contact with the real world.

Think of it this way:

> A model is like an engine. A production system is the entire car — fuel supply, instruments, safety systems, and a mechanic who monitors it while it runs.

This document describes every component of that car.

---

## 2. Why This Is Hard

### 2.1 Crypto Data Is Noisy and Unpredictable

Crypto markets move 24/7, react to tweets, regulatory announcements, and whale movements. Unlike stock markets, there is no closing bell — the data never stops arriving.

This creates real engineering problems:
- **Late-arriving data** — a data source might send yesterday's record today. Your system must handle this without corrupting stored data.
- **Missing data** — an API might go down for 10 minutes. Your system must detect and fill gaps.
- **Outliers** — a flash crash can send a price to near-zero for one minute before recovering. Your model must not treat this as a real signal.

### 2.2 The #1 Reason ML Models Fail in Production: Data Leakage

**Data leakage** means your model accidentally sees future information during training. This makes backtest results look amazing, but the model is completely useless in production.

Example of leakage:
> You compute a 7-day rolling average of sentiment. If you compute it on the full dataset first, then split into train/test, the training data contains sentiment that was computed using future data points. The model learned from the future — but in production, the future doesn't exist yet.

The solution is **point-in-time correctness**: every feature must be computed using only information that was available at that exact moment in time. We enforce this with a **Feature Store**.

### 2.3 The #1 Reason Models Degrade Silently: No Monitoring

A model trained in January may be accurate through March but completely wrong by June because the market regime changed. Without monitoring, nobody notices until real damage is done.

The solution is a **Monitoring + Feedback Loop** that automatically detects when the model is drifting and triggers retraining.

---

## 3. Architecture Overview

Below is the complete data flow, from raw market data to a prediction the user sees:

```
[ Data Sources ]
  ├── CoinGecko API        (historical OHLC, market cap, volume)
  ├── Binance WebSocket    (live price ticks, order book)
  ├── CryptoPanic API      (news + sentiment)
  └── Public RPC endpoints (blockchain on-chain metrics)
          │
          ▼
[ Ingestion Layer ]
  ├── Redpanda             (streaming: live ticks → topic per coin)
  └── Prefect DAGs         (batch: hourly OHLC history, daily sentiment)
          │
          ▼
[ Raw Storage — MinIO ]
  └── Parquet files, time-partitioned, immutable, append-only
      s3://raw/ohlc/{coin}/{year}/{month}/{day}.parquet
          │
          ▼
[ Validation — Great Expectations ]
  └── Schema checks, null checks, range checks, late-arrival detection
          │
          ▼
[ Feature Pipeline — Prefect DAG ]
  └── Technical indicators, sentiment scores, on-chain metrics
      All computed with point-in-time correctness (no leakage)
          │
          ▼
[ Feature Store — Feast ]
  ├── Offline Store → DuckDB (used for model training)
  └── Online Store → Redis   (used for real-time serving, <5ms)
          │
       ┌──┴──┐
       │     │
       ▼     ▼
 [Training] [Serving]
  Prefect    FastAPI
  PyTorch    Redis cache
  TFT+GPU    Feast online
  Optuna     ONNX runtime
  MLflow     Quantile outputs
       │
       ▼
[ Model Registry — MLflow ]
  └── Staging → Production lifecycle with approval gates
          │
          ▼
[ Monitoring ]
  ├── Evidently AI    (data drift, model drift)
  ├── Prometheus      (latency, throughput, error rates)
  ├── Grafana         (dashboards for all of the above)
  └── Label Joiner    (connects predictions to actual prices after delay)
          │
          ▼
[ Feedback Loop — Prefect ]
  └── Drift detected → auto-trigger retraining DAG → new model → deploy
```

Every box in this diagram is a **separate, independently testable component**. They talk to each other through well-defined interfaces. This is what makes the system maintainable.

---

## 4. Layer 1 — Data Sources

### What this layer does
It defines exactly what external data we pull and why.

### Data Source 1: CoinGecko API (Free Tier)

CoinGecko is the primary source for structured market data. We use it for:

| Data Type | What it means | Used for |
|---|---|---|
| OHLC candles | Open, High, Low, Close prices per time period | Training features |
| Volume | How much of the coin was traded | Trading signal |
| Market cap | Total value of all coins in circulation | Normalization |
| Price change % | 1h, 24h, 7d relative changes | Target variable candidates |
| Sparkline | 7-day mini price chart | Quick trend features |

**Rate limits:** Free tier allows 10–30 calls/minute depending on endpoint (OHLC history endpoints are more restricted than market data endpoints). We handle this with:
- Request queuing: all CoinGecko calls go through a shared async rate-limiter set to 8 calls/minute (conservative)
- Exponential backoff: on 429 response, retry after 2s, 4s, 8s, 16s (max 4 retries)
- After 4 retries: return partial data with `"COINGECKO_RATE_LIMITED"` flag rather than failing the request

### Data Source 2: Binance Public WebSocket (Free, No Key Required)

Binance exposes real-time market data for free via WebSocket. We subscribe to:

| Stream | What it gives us |
|---|---|
| `<symbol>@trade` | Every individual trade as it happens |
| `<symbol>@kline_1m` | 1-minute candlestick updates in real time |
| `<symbol>@depth` | Order book top 20 bids and asks |
| `<symbol>@bookTicker` | Best bid and ask price at all times |

**Why this matters:** Order book depth tells us whether a price move has real support behind it or is likely to reverse. This is a signal most prediction systems ignore.

### Data Source 3: CryptoPanic API (Free Tier)

CryptoPanic aggregates crypto news from hundreds of sources and provides:
- Article titles and links
- Coin tags (which coin each article is about)
- Community votes (bullish/bearish signals from readers)
- Timestamps

We convert this into a **rolling sentiment score** per coin per time window.

### Data Source 4: Public Blockchain RPC (Free, No API Key)

For on-chain metrics and wallet balances we query public RPC endpoints — no registration or API key required:

| Chain | Free Public RPC URL | Chain ID |
|---|---|---|
| Ethereum | `https://eth.llamarpc.com` | 1 |
| Ethereum (backup) | `https://rpc.ankr.com/eth` | 1 |
| BSC | `https://bsc-dataseed.binance.org` | 56 |
| Theta | `https://eth-rpc-api.thetatoken.org/rpc` | 361 |
| Theta Testnet | `https://eth-rpc-api-testnet.thetatoken.org/rpc` | 365 |

**Failure handling:** If a chain's RPC is unreachable (timeout 5s), the balance for that chain is returned as `null` with a `"chain_unavailable"` flag. The endpoint always returns HTTP 200 with a partial result rather than failing entirely — the caller knows which chains succeeded via the `flags` field in the response.

---

## 5. Layer 2 — Data Ingestion

### What this layer does
It takes raw data from external sources and gets it into our system reliably, handling failures, duplicates, and rate limits along the way.

### Two ingestion modes: Streaming and Batch

Real-world data comes in two speeds:

**Streaming** = data arrives continuously, second by second
**Batch** = data is collected and processed in scheduled chunks (every hour, every day)

We use both because different data sources suit different modes.

### Streaming: Redpanda

**What is Redpanda?**
Redpanda is a message queue — think of it as a conveyor belt. The Binance WebSocket pushes live price ticks onto the belt, and our processing system picks them up from the other end. If processing falls behind, the belt holds the messages until they can be consumed.

**Why not just use the WebSocket directly?**
Without a queue, if our processing code crashes or slows down, we lose data permanently. Redpanda acts as a buffer — it stores messages durably so nothing is lost even if the consumer goes offline for minutes.

**Topic structure:**
```
redpanda topic: btc-trades       → all BTC trades
redpanda topic: eth-trades       → all ETH trades
redpanda topic: btc-orderbook    → BTC order book snapshots
redpanda topic: market-sentiment → news sentiment events
```

Each topic is a separate stream, so different consumers can read them independently without affecting each other.

### Batch: Prefect DAGs

**What is Prefect?**
Prefect is an orchestration tool. It runs scheduled jobs (called DAGs — Directed Acyclic Graphs) and handles retries, dependencies, and failure notifications automatically.

Think of it like cron jobs, but smart — it knows which tasks depend on which other tasks, retries failed tasks with backoff, and gives you a dashboard to see what ran and what failed.

**Our Prefect DAGs:**

```
DAG: hourly_ohlc_ingestion
  ├── fetch_coingecko_ohlc (for each coin)
  ├── validate_schema
  ├── write_to_minio
  └── trigger_feature_pipeline

DAG: daily_sentiment_ingestion
  ├── fetch_cryptopanic_news
  ├── score_sentiment
  ├── write_to_minio
  └── trigger_feature_pipeline

DAG: daily_onchain_ingestion
  ├── fetch_rpc_metrics
  ├── validate_schema
  └── write_to_minio
```

**Idempotency** — each DAG run is idempotent, meaning running it twice produces the same result as running it once. This means we can safely retry failed runs without creating duplicate data.

---

## 6. Layer 3 — Raw Storage

### What this layer does
It stores all raw data in a durable, organized, and queryable format — exactly as received, without modification.

### Why store raw data at all?

Storing raw data (before any processing) is critical because:
1. **Reprocessing** — if we discover a bug in our feature engineering code, we can recompute features from scratch using the original raw data
2. **Auditing** — we can always prove where a prediction came from
3. **Data versioning** — we can compare model versions that used different feature logic on the same raw data

### MinIO (Self-Hosted S3)

**What is MinIO?**
MinIO is an S3-compatible object storage server that runs in Docker. It behaves exactly like Amazon S3 — the same API, the same concepts — but it runs entirely on your machine for free.

**Storage structure:**
```
minio/
  raw/
    ohlc/
      bitcoin/
        2026/03/22/hourly.parquet
        2026/03/21/hourly.parquet
      ethereum/
        2026/03/22/hourly.parquet
    sentiment/
      2026/03/22/daily.parquet
    onchain/
      2026/03/22/daily.parquet
  features/
    (written by feature pipeline, read by training and serving)
```

### Parquet Format

We store data as **Parquet files** instead of CSV because:
- **10x smaller** than CSV (columnar compression)
- **100x faster** to query specific columns (you don't read the whole file)
- **Schema-enforced** — every column has a declared type, preventing silent corruption
- **Native support in DuckDB, Pandas, and PySpark** — no conversion needed

### Partitioning Strategy

Files are partitioned by **coin → year → month → day**. This means when we query "give me all BTC data from March 2026", the storage layer returns only the March 2026 partition instead of scanning everything. This makes queries fast at scale.

---

## 7. Layer 4 — Data Validation

### What this layer does
It checks every batch of incoming data for problems before it enters the system. Bad data caught here never reaches the model.

### Great Expectations

**What is Great Expectations?**
Great Expectations is a data validation library. You define rules ("expectations") about what your data should look like, and it tells you whether the data passes or fails those rules.

Think of it like unit tests, but for data.

**Expectations we enforce:**

| Check | What it catches |
|---|---|
| `expect_column_to_exist("close")` | API changed its schema |
| `expect_column_values_to_not_be_null("timestamp")` | Missing timestamps |
| `expect_column_values_to_be_between("close", 0, 10_000_000)` | Flash crash artifacts |
| `expect_column_values_to_be_increasing("timestamp")` | Out-of-order records |
| `expect_column_values_to_match_regex("symbol", "^[A-Z]{2,10}$")` | Malformed coin symbols |
| Row count check | API returning empty responses |

**Late-arriving data handling:**
If data for 14:00 arrives at 15:30, we detect it by checking whether the record's timestamp is more than 30 minutes behind the current time. Late records are written to a separate `late_arrivals/` partition and reprocessed in the next pipeline run, so they don't disrupt the current batch.

**What happens on failure:**
If validation fails, the batch is quarantined — written to `quarantine/` in MinIO — and a Prefect alert fires. The pipeline does not proceed, and the downstream feature pipeline is not triggered. This prevents bad data from silently corrupting the model.

---

## 8. Layer 5 — Feature Engineering

### What this layer does
It transforms raw OHLC/sentiment/on-chain data into the numerical signals (features) that the model actually learns from.

### What is a Feature?

A feature is a number that captures something meaningful about the market at a point in time.

Example: Instead of feeding the model raw closing prices (e.g. $43,218), we give it:
- RSI = 67.3 (momentum — is the coin overbought?)
- 24h volume change = +34% (are people trading more than usual?)
- Sentiment score = 0.72 (is the news mostly positive?)

These features are more informative than raw price because they are **normalized**, **relative**, and **interpretable**.

### Technical Indicator Features (from OHLC data)

| Feature | What it measures | Why it matters |
|---|---|---|
| RSI (14-period) | Relative Strength Index — momentum | Identifies overbought/oversold conditions |
| MACD | Moving Average Convergence Divergence | Trend direction and strength |
| Bollinger Bands (upper/lower/width) | Price volatility envelope | Identifies breakout conditions |
| ATR (14-period) | Average True Range — volatility | How much the price moves per candle on average |
| OBV | On-Balance Volume — volume trend | Is volume supporting the price move? |
| Stochastic Oscillator | Momentum relative to recent range | Identifies reversal points |
| EMA (9, 21, 50, 200) | Exponential Moving Averages | Trend direction at multiple timescales |
| Price returns (1h, 4h, 24h, 7d) | Relative price change | Raw momentum signal |
| Rolling volatility (24h, 7d) | Standard deviation of returns | Risk regime signal |
| Volume z-score | How unusual current volume is | Breakout / anomaly detection |

### Sentiment Features (from CryptoPanic)

| Feature | How we compute it |
|---|---|
| Hourly sentiment score | Weighted average of news votes in last 60 minutes |
| 24h sentiment score | Weighted average over last 24 hours |
| Sentiment momentum | Is sentiment improving or deteriorating? |
| News volume | Number of articles in last hour (attention proxy) |
| Sentiment divergence | Price going up while sentiment going down = warning signal |

**Sentiment scoring method:**
Each CryptoPanic article has community votes (bullish/bearish/important). We compute:
```
score = (bullish_votes - bearish_votes) / (total_votes + 1)
```
Then we apply a time-decay weighted average so recent news matters more than old news.

### On-Chain Features (from blockchain RPC)

| Feature | What it tells us |
|---|---|
| Active addresses (24h) | How many unique wallets transacted — adoption proxy |
| Transaction count | Network usage |
| Average transaction value | Are large or small players active? |
| Exchange inflows | Coins moving to exchanges = potential sell pressure |
| Exchange outflows | Coins leaving exchanges = potential accumulation |

### Point-in-Time Correctness (No Leakage)

This is the most important engineering constraint in the entire pipeline.

**The problem:**
If you compute a 7-day sentiment rolling average on a dataset that covers January through June, then split into train (January–April) and test (May–June), the April training data's 7-day average includes May data. The model learns from the future. In backtesting it looks great. In production it fails.

**The solution:**
Every feature is computed in a **time-bounded window** — for any point in time T, we only use data from timestamps strictly before T. The Feature Store (Feast) enforces this automatically using point-in-time joins when constructing training datasets.

---

## 9. Layer 6 — Feature Store

### What this layer does
It stores computed features in two forms: one optimized for training (offline), one optimized for real-time serving (online). It guarantees that the features used during training are identical to the features used during serving.

### Why a Feature Store?

Without a feature store, this happens:
1. Data scientist computes features with a Pandas script for training
2. Engineer re-implements the same logic in a FastAPI endpoint for serving
3. The two implementations differ subtly — different rounding, different window edges
4. The model performs differently in production than in testing
5. Nobody knows why

A feature store solves this by being the **single source of truth** for features. Training reads from it. Serving reads from it. The code is written once.

### Feast (Open Source Feature Store)

**What is Feast?**
Feast is an open-source feature store. It manages two stores:

**Offline Store (DuckDB)** — used during model training
- Contains the full historical feature matrix (all coins, all timestamps)
- Supports point-in-time joins to construct training datasets without leakage
- Queried by the training pipeline when building training/validation sets

**Online Store (Redis)** — used during prediction serving
- Contains only the most recent feature values for each coin
- Updated every minute by the **streaming consumer** (see below)
- Queried by FastAPI in <5ms when serving a prediction request

**Feature definitions (simplified):**
```python
# feast feature view definition
crypto_features = FeatureView(
    name="crypto_features",
    entities=["coin_symbol"],
    ttl=timedelta(hours=2),
    features=[
        Feature("rsi_14", ValueType.FLOAT),
        Feature("macd", ValueType.FLOAT),
        Feature("sentiment_1h", ValueType.FLOAT),
        Feature("volume_zscore", ValueType.FLOAT),
        # ... 50+ features
    ],
    source=file_source  # reads from MinIO parquet
)
```

### Streaming Consumer — Feast Online Store Updater

The gap between Redpanda and the Feast online store is bridged by a dedicated **streaming consumer** service. This is a Python process (using `confluent-kafka` consumer) that:

1. Subscribes to Redpanda topics (`btc-trades`, `eth-trades`, etc.)
2. Aggregates incoming ticks into 1-minute windows
3. Computes the subset of features that can be updated from a single candle (price returns, volume z-score, rolling momentum)
4. Calls `feast.write_to_online_store()` to push updated features into Redis

**Full feature refresh** (all 50+ features including RSI, MACD, Bollinger Bands) requires a longer historical window and is handled by the Prefect hourly batch DAG, which reads from MinIO, recomputes all features, and calls `feast.materialize_incremental()`.

This means:
- Price-based features: updated every 1 minute via streaming consumer
- Technical indicator features: updated every hour via batch DAG
- Sentiment features: updated every hour via batch DAG

The streaming consumer runs as its own Docker Compose service (`stream-consumer`).

---

## 10. Layer 7 — Model Training Pipeline

### What this layer does
It trains the prediction model on historical data, tunes hyperparameters, validates performance on held-out data, and decides whether the new model is better than the current one.

### The Model: Temporal Fusion Transformer (TFT)

**What is TFT?**
The Temporal Fusion Transformer is a deep learning model published by Google DeepMind specifically for multi-horizon time-series forecasting. It is the state of the art for this problem class.

What makes TFT special:

| Feature | What it means for us |
|---|---|
| Multi-horizon output | Predicts 1h, 24h, 7d in a single forward pass |
| Quantile outputs | Returns P10, P50, P90 — a prediction range, not just a point estimate |
| Variable selection | Learns which features matter most and shows you via attention weights |
| Handles mixed inputs | Can use static (coin metadata) + time-varying (OHLC) + known-future inputs |
| Interpretable attention | You can visualize which past timesteps the model focused on |

**What are quantile outputs?**
Instead of saying "BTC will be $45,000 tomorrow", the model says:
- P10: $41,200 (10% chance price is below this)
- P50: $44,800 (median prediction — the most likely price)
- P90: $48,300 (90% chance price is below this)

This is honest. A point prediction pretends certainty that does not exist. Quantile outputs communicate uncertainty — which is the most valuable thing a prediction system can do.

### Fallback Model: LightGBM Ensemble

For coins with insufficient history (fewer than 500 data points), TFT cannot be reliably trained. In this case the system automatically falls back to a **LightGBM ensemble**:

- 3 LightGBM models trained with different random seeds
- Predictions averaged across the ensemble
- Confidence = inverse of prediction variance across models

LightGBM also supports `device='cuda'` so it trains on your GPU.

### Training Pipeline (Prefect DAG)

```
DAG: train_model
  │
  ├── 1. load_training_data
  │       Pull feature matrix from Feast offline store
  │       Apply time-series aware train/validation split
  │
  ├── 2. validate_data_quality
  │       Check feature completeness per coin
  │       Route to TFT or LightGBM based on data availability
  │
  ├── 3. hyperparameter_optimization (Optuna)
  │       Run N trials with different hyperparameters
  │       Each trial trains on training set, evaluates on validation set
  │       Best hyperparameters selected automatically
  │
  ├── 4. train_final_model (PyTorch Lightning + CUDA)
  │       Train TFT with best hyperparameters
  │       GPU-accelerated on your RTX 5060
  │       Early stopping to prevent overfitting
  │       Checkpoint best epoch based on validation loss
  │
  ├── 5. backtest (Walk-Forward Validation)
  │       See section below — this is critical
  │
  ├── 6. evaluate_model
  │       Compute MAE, RMSE, directional accuracy, quantile coverage
  │       Compare against current production model
  │
  └── 7. register_model (MLflow)
          If new model is better → register to Staging
          Human or automated gate → promote to Production
```

### Walk-Forward Validation (Backtesting Without Leakage)

**What is walk-forward validation?**

Normal train/test split would be: train on Jan–Apr, test on May–Jun. But for time series, this is wrong because May–Jun is a single window — if the market behaves differently in that window, the test result is misleading.

Walk-forward validation tests the model across multiple time windows:

```
Round 1: Train Jan–Feb → Test Mar
Round 2: Train Jan–Mar → Test Apr
Round 3: Train Jan–Apr → Test May
Round 4: Train Jan–May → Test Jun
```

Each round expands the training window and tests on the next fresh month. The final performance metric is the average across all rounds. This is much more honest.

### Hyperparameter Tuning with Optuna

**What is Optuna?**
Optuna is a hyperparameter optimization library. Instead of manually trying different learning rates and model sizes, Optuna tries combinations intelligently using Bayesian optimization — it learns from previous trials which configurations are likely to work and focuses its search there.

**Hyperparameters we tune:**
- Learning rate (1e-5 to 1e-2)
- Hidden layer size (64, 128, 256)
- Number of attention heads (1, 2, 4, 8)
- Dropout rate (0.1 to 0.4)
- Training window length (30, 60, 90, 180 days)
- Batch size (32, 64, 128)

**Optuna budget:** `n_trials=50, timeout=3600` (1 hour max). On an RTX 5060, each TFT trial takes ~3–5 minutes, so 50 trials completes in roughly 2–4 hours without the timeout. The timeout ensures CI and scheduled retraining runs do not block indefinitely. The best trial found within the budget is used.

---

## 11. Layer 8 — Model Registry

### What this layer does
It stores trained model artifacts with full metadata, tracks which version is in production, and enables rollback if a new model performs badly.

### MLflow Model Registry

**What is MLflow?**
MLflow is an open-source platform for managing the machine learning lifecycle. It tracks:
- Every training run (hyperparameters, metrics, training data version)
- Model artifacts (the actual model weights)
- Model versions and their lifecycle stage

**Model lifecycle:**
```
Experiment → Staging → Production → Archived
```

Every trained model starts as a versioned experiment. If it beats the current production model in backtesting, it moves to **Staging** for review. After verification it is promoted to **Production**. The previous production model is moved to **Archived** (not deleted — available for rollback).

**Metadata stored per model:**
```
model_version: 47
training_date: 2026-03-22
training_window: 2025-09-01 to 2026-03-21
dataset_version: v23
feature_version: v8
coins_trained: [BTC, ETH, THETA, TFUEL, ...]
validation_mae_1h: 0.023
validation_mae_24h: 0.041
validation_mae_7d: 0.089
directional_accuracy_24h: 0.57
backtest_rounds: 6
```

This metadata tells us exactly what data and feature logic produced this model, so we can reproduce any model version.

---

## 12. Layer 9 — Serving Layer

### What this layer does
It takes an incoming prediction request and returns a prediction in under 200ms by combining the online feature store, cached predictions, and the trained model.

### Inference runs on CPU vs GPU

The FastAPI serving container runs inference on **CPU using ONNX Runtime**. GPU is reserved for training (the `trainer` service). This is intentional:
- ONNX Runtime on CPU achieves < 50ms per prediction for TFT at this scale
- Avoids the complexity of sharing GPU memory between training and serving containers
- The training container uses `deploy.resources.reservations.devices` for GPU passthrough (see Section 15)

### Request Flow for `/predict`

```
Client sends: POST /predict { "symbol": "BTC" }
      │
      ▼
FastAPI receives request
      │
      ▼
Check Redis cache
  └── Cache hit (< 1 min old)? → Return cached prediction immediately
  └── Cache miss → continue
      │
      ▼
Fetch current features from Feast online store (Redis, <5ms)
      │
      ▼
  ┌───┴─────────────────────────────────────────────┐
  │ COLD-START DECISION TREE                        │
  │                                                 │
  │ Case 1: Features found, freshness < 2h          │
  │   → proceed to inference normally               │
  │                                                 │
  │ Case 2: Features missing (coin never seen)      │
  │   → fetch last 30 candles from CoinGecko API    │
  │   → compute features on-demand (adds ~800ms)    │
  │   → add flag: "COLD_START_ON_DEMAND_FEATURES"  │
  │   → proceed to inference with reduced confidence│
  │                                                 │
  │ Case 3: System just started, Redis empty        │
  │   → same as Case 2 for all coins               │
  │   → system auto-warms after first Prefect run  │
  │                                                 │
  │ Case 4: Features stale (TTL 2h expired)         │
  │   → same as Case 2, add flag: "STALE_FEATURES" │
  └─────────────────────────────────────────────────┘
      │
      ▼
Load ONNX model from memory (pre-loaded at startup)
      │
      ▼
Run inference (< 50ms ONNX CPU, degrades to < 900ms for cold-start)
      │
      ▼
Compute confidence score and data quality flags
      │
      ▼
Store prediction in Redis cache (TTL: 60 seconds)
      │
      ▼
Log prediction to PostgreSQL (for later comparison with actuals)
      │
      ▼
Return response
```

### Prediction Response Schema

Every prediction response follows this structure:

```json
{
  "symbol": "BTC",
  "current_price": 43218.50,
  "predictions": {
    "1h": {
      "p10": 42800.00,
      "p50": 43450.00,
      "p90": 44100.00,
      "direction": "up",
      "direction_confidence": 0.61
    },
    "24h": {
      "p10": 41200.00,
      "p50": 44800.00,
      "p90": 48300.00,
      "direction": "up",
      "direction_confidence": 0.55
    },
    "7d": {
      "p10": 38000.00,
      "p50": 45500.00,
      "p90": 53000.00,
      "direction": "up",
      "direction_confidence": 0.51
    }
  },
  "model_info": {
    "model_version": 47,
    "model_type": "TFT",
    "trained_on": "2026-03-21"
  },
  "confidence": {
    "overall": 0.72,
    "data_completeness": 0.95,
    "feature_freshness_seconds": 38,
    "regime_familiarity": 0.81
  },
  "data_quality": {
    "ohlc_gaps_24h": 0,
    "sentiment_available": true,
    "onchain_available": true,
    "flags": []
  },
  "generated_at": "2026-03-22T14:23:11Z"
}
```

**Why this schema design?**
- `p10/p50/p90` communicate uncertainty honestly — the range tells users how confident the model is
- `direction_confidence` tells users when to trust directional predictions (below 0.55 = coin flip, don't trust)
- `flags` in `data_quality` explain any reliability issues: `["OHLC_GAP_DETECTED", "SENTIMENT_STALE"]`
- `regime_familiarity` detects if current market conditions are unusual compared to training data — a low score means "I've never seen conditions like this"

### ONNX Export for Fast Inference

After training with PyTorch, we export the model to **ONNX format** (Open Neural Network Exchange). ONNX models:
- Run on CPU without requiring PyTorch
- Are 2–5x faster at inference than native PyTorch
- Can be served by any ONNX-compatible runtime

### Redis Caching

Predictions are cached in Redis for 60 seconds. If 100 users ask for the BTC prediction simultaneously, only one inference call is made — the other 99 are served from cache instantly.

---

## 13. Layer 10 — Monitoring & Observability

### What this layer does
It watches the system continuously and raises alerts when something goes wrong — whether that's bad data, a drifting model, or slow response times.

### Three Monitoring Layers

#### A. Data Monitoring (Evidently AI)

Tracks whether incoming data looks similar to training data.

| Check | Alert trigger |
|---|---|
| Feature distribution shift | KS-test p-value < 0.05 for any feature |
| Missing value rate | > 5% nulls in any feature column |
| Volume anomaly | Trade volume > 5 standard deviations from mean |
| Price spike detection | Single-candle move > 20% (flash crash guard) |

When a distribution shift is detected, it could mean:
- A new market regime (bull/bear market transition)
- A data pipeline bug
- A change in the upstream API

**Ground truth delay handling:**
We cannot evaluate 24h predictions immediately — we have to wait 24 hours to see if they were correct. The Label Joiner service runs hourly, looks up predictions made 1h/24h/7d ago, matches them to actual prices, and writes the results to a performance database. This is how we compute real-world model accuracy over time.

#### B. Model Monitoring (Evidently AI)

Tracks whether model predictions are drifting.

| Check | What it means |
|---|---|
| Prediction distribution shift | Are predictions clustering in unusual ranges? |
| Quantile coverage | Is P90 actually above actual price 90% of the time? |
| Directional accuracy (rolling 7d) | Is the model still better than a coin flip? |
| MAE trend | Is prediction error increasing over time? |

#### C. Infrastructure Monitoring (Prometheus + Grafana)

Tracks system health.

| Metric | Alert threshold |
|---|---|
| `/predict` latency P99 | > 500ms |
| `/predict` error rate | > 1% |
| Feature freshness | > 5 minutes behind |
| Redis memory usage | > 80% |
| Redpanda consumer lag | > 10,000 messages |

**Grafana Dashboard panels:**
- Real-time prediction accuracy per coin
- Data pipeline lag
- Model drift indicators
- System latency histograms
- Alert history

---

## 14. Layer 11 — Feedback Loop & Auto-Retraining

### What this layer does
It closes the loop: when monitoring detects problems, it automatically triggers a retraining pipeline, evaluates the new model against the old one, and deploys it if it is better.

### Trigger Conditions

Any of these events trigger the retraining DAG:

| Trigger | Threshold |
|---|---|
| Rolling 7d directional accuracy | Drops below 52% |
| P50 MAE (24h) | Increases by > 20% vs baseline |
| Feature distribution KS-test | Fails for > 3 features simultaneously |
| Scheduled retraining | Every Sunday at 02:00 UTC |

### Retraining DAG (Prefect)

```
Trigger: drift_detected or schedule
      │
      ▼
ingest_fresh_data
  └── Pull latest OHLC + sentiment + on-chain
      │
      ▼
generate_features
  └── Recompute feature matrix with latest data
      │
      ▼
train_new_model
  └── Same pipeline as Section 10
      │
      ▼
compare_models
  └── Run both old and new model on last 30 days
      Is new model better on MAE and directional accuracy?
      │
  ┌───┴───┐
 YES      NO
  │        │
  ▼        ▼
promote  keep current model
new      send alert for human review
model
  │
  ▼
update_online_store
  └── Feast online store updated with new model's feature requirements
      │
      ▼
deploy_to_fastapi
  └── Load new ONNX model, hot-swap without downtime
```

### Rollback Strategy

If a newly deployed model performs worse than expected in the first hour of production:
1. Prometheus detects latency or error rate spike
2. Alert fires
3. Prefect rollback DAG triggers automatically
4. Previous MLflow model version is loaded
5. Online store reverts to previous feature version
6. Downtime: < 30 seconds

---

## 15. Infrastructure — Docker Compose

### What this layer does
It packages all 12 services so the evaluator can run the entire system with one command: `docker-compose up`.

### Host Prerequisite: NVIDIA Container Toolkit

**Before running `docker-compose up`**, the host machine must have the NVIDIA Container Toolkit installed. This is a one-time setup that allows Docker containers to access the GPU.

Install on Windows (WSL2) or Linux:
```bash
# Ubuntu / WSL2
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list \
  | sudo tee /etc/apt/sources.list.d/nvidia-docker.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo systemctl restart docker
```

Verify: `docker run --rm --gpus all nvidia/cuda:12.0-base nvidia-smi`

If the NVIDIA Container Toolkit is not installed, the `trainer` service will fail to start. The `fastapi` service will still start and serve predictions using CPU inference — only training is blocked.

### GPU Passthrough: Which Services Use the GPU

Only the `trainer` service mounts the GPU. All other services run on CPU.

```yaml
services:
  trainer:
    # GPU passthrough — requires NVIDIA Container Toolkit on host
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]

  # All other services run on CPU — no GPU config needed
  minio:           # S3-compatible object storage
  redpanda:        # Kafka-compatible message queue
  redis:           # Online feature store + prediction cache
  stream-consumer: # Redpanda → Feast online store updater (CPU)
  prefect-server:  # Prefect UI + API
  prefect-worker:  # Executes DAGs
  feast:           # Feature materialization service
  mlflow:          # Experiment tracking + model registry
  fastapi:         # Prediction API — CPU ONNX inference, no GPU needed
  prometheus:      # Metrics collection
  grafana:         # Dashboards
  evidently:       # Data + model drift reports
  postgres:        # MLflow backend + prediction logs
```

**Note:** The `fastapi` service runs ONNX CPU inference at < 50ms per prediction. It does not require GPU access. Sharing GPU memory between training and serving containers would increase complexity without meaningful latency improvement at this scale.

### Ports (all accessible locally)

| Service | URL | Purpose |
|---|---|---|
| FastAPI | http://localhost:8000 | Prediction API + Swagger docs |
| Prefect UI | http://localhost:4200 | DAG runs and schedules |
| MLflow UI | http://localhost:5000 | Experiments and model registry |
| Grafana | http://localhost:3001 | Monitoring dashboards |
| MinIO Console | http://localhost:9001 | Raw data browser |
| Redpanda Console | http://localhost:8080 | Message queue browser |

---

## 16. API Endpoints

### Standard Error Envelope

All endpoints return errors in this consistent shape:

```json
{
  "error": "Human-readable description of what went wrong",
  "code": "MACHINE_READABLE_ERROR_CODE",
  "details": "Optional: technical detail, upstream status code, field name, etc.",
  "request_id": "uuid-for-tracing"
}
```

**Common error codes across all endpoints:**

| HTTP Status | Code | When |
|---|---|---|
| 400 | `VALIDATION_ERROR` | Request body fails schema validation |
| 404 | `SYMBOL_NOT_FOUND` | Coin symbol not recognized by CoinGecko |
| 422 | `INSUFFICIENT_DATA` | Not enough data to compute the requested result |
| 422 | `UNSUPPORTED_CONTENT_TYPE` | Non-HTML URL passed to `/scrape` |
| 500 | `INTERNAL_ERROR` | Unexpected server-side failure |
| 502 | `UPSTREAM_FETCH_FAILED` | External API (CoinGecko, RPC, etc.) returned an error |
| 503 | `MODEL_NOT_READY` | Model has not been trained yet (first startup before training completes) |

**`MODEL_NOT_READY` behaviour:** On cold start, before the first training run completes, `/predict` returns HTTP 503 with `"code": "MODEL_NOT_READY"` and `"details": "Run POST /model/train to initialize the model"`. This is explicit and actionable rather than a silent failure or a dummy prediction.

---

### `POST /predict`
Multi-horizon price prediction with quantile outputs and confidence scores.

**Request:**
```json
{ "symbol": "BTC" }
```

**Response:** See full schema in Section 12.

---

### `GET /aggregate`
Real cross-coin market metrics — not dummy data.

**Response:**
```json
{
  "global": {
    "total_market_cap_usd": 2340000000000,
    "btc_dominance_pct": 52.3,
    "fear_greed_index": 67,
    "fear_greed_label": "Greed"
  },
  "top_movers_24h": {
    "gainers": [{"symbol": "SOL", "change_pct": 8.2}, ...],
    "losers":  [{"symbol": "AVAX", "change_pct": -4.1}, ...]
  },
  "volume_leaders": [...],
  "cross_asset_correlation": {
    "btc_sp500_30d": 0.43,
    "btc_gold_30d": 0.21,
    "btc_dxy_30d": -0.38
  }
}
```

---

### `POST /scrape`
Extracts structured content from a URL — title, main text, coin mentions, publication date, and sentiment score.

**Implementation stack:**
- **HTML parsing:** `trafilatura` — purpose-built for article extraction, handles paywalls and clutter better than BeautifulSoup
- **Sentiment:** VADER (`nltk.sentiment.vader`) — free, no API key, calibrated for short social/news text
- **Summarization:** TextRank extractive summarization via `sumy` — no paid API, picks the 3 most representative sentences
- **Coin detection:** regex match against a maintained list of coin symbols and full names

**Feature store integration:** The `/scrape` result is informational only — it does NOT write back into the Feast feature store automatically. The CryptoPanic batch DAG is the authoritative sentiment data source. If the caller wants to influence predictions, they should use the CryptoPanic pipeline, not `/scrape`.

**Request:**
```json
{ "url": "https://cointelegraph.com/news/bitcoin-hits-new-high" }
```

**Response:**
```json
{
  "url": "...",
  "title": "Bitcoin Hits New High",
  "published_at": "2026-03-22T10:00:00Z",
  "coin_mentions": ["BTC"],
  "sentiment_score": 0.81,
  "sentiment_label": "Bullish",
  "word_count": 843,
  "summary": "Bitcoin reached a new all-time high today...",
  "scrape_method": "trafilatura"
}
```

**Error cases:**
- URL returns non-HTML (PDF, image) → HTTP 422, `"code": "UNSUPPORTED_CONTENT_TYPE"`
- URL returns 403/404 → HTTP 502, `"code": "UPSTREAM_FETCH_FAILED"`, includes HTTP status in `details`
- Article too short to summarize (< 100 words) → `"summary": null`, no error

---

### `POST /blockchain/balance`
Multi-chain wallet balance lookup using public free RPC endpoints.

**Request:**
```json
{ "address": "0xabc..." }
```

**Response (all chains available):**
```json
{
  "address": "0xabc...",
  "chains": {
    "ethereum": { "balance_native": 1.432, "native_symbol": "ETH", "balance_usd": 4821.50, "status": "ok" },
    "theta":    { "balance_native": 500.0,  "native_symbol": "THETA", "balance_usd": 212.00, "status": "ok" }
  },
  "total_balance_usd": 5033.50,
  "flags": []
}
```

**Response (one chain unavailable):**
```json
{
  "address": "0xabc...",
  "chains": {
    "ethereum": { "balance_native": 1.432, "native_symbol": "ETH", "balance_usd": 4821.50, "status": "ok" },
    "theta":    { "balance_native": null, "native_symbol": "THETA", "balance_usd": null, "status": "unavailable" }
  },
  "total_balance_usd": 4821.50,
  "flags": ["THETA_RPC_UNAVAILABLE"]
}
```

The endpoint always returns HTTP 200 with a partial result. Callers can check `status` per chain and `flags` at the top level.

---

### `POST /risk`
Multi-factor risk score combining volatility, drawdown, VaR, and sentiment.

**Input contract:**
- `symbol` (required): coin identifier used to fetch sentiment and liquidity from Feast online store
- `data` (optional): caller-supplied price array for volatility/VaR computation. If omitted, the system fetches the last 30 days of closing prices from the feature store automatically.
- Minimum array length if `data` is provided: **30 values**. Below this, VaR is statistically meaningless. If fewer than 30 values are supplied, the endpoint returns HTTP 422 with `"code": "INSUFFICIENT_DATA"` and a message explaining the minimum.
- `sentiment_risk` and `liquidity_risk` are always sourced from the **Feast online store**, not from the `data` array. If the feature store has no record for the symbol (cold-start), both components fall back to `0.5` (neutral) and a `"SENTIMENT_FROM_FALLBACK"` flag is added.

**Request:**
```json
{ "symbol": "BTC", "data": [43000, 42500, 44100, ...] }
```

**Or without data (fetches automatically):**
```json
{ "symbol": "BTC" }
```

**Response:**
```json
{
  "symbol": "BTC",
  "risk_score": 0.43,
  "risk_label": "Moderate",
  "components": {
    "volatility_30d": 0.38,
    "max_drawdown_30d": -0.12,
    "value_at_risk_95": -0.067,
    "sentiment_risk": 0.21,
    "liquidity_risk": 0.15
  },
  "data_source": "caller_supplied",
  "data_points_used": 90,
  "flags": [],
  "interpretation": "Moderate risk. Historical 30d volatility is within normal range. Sentiment is neutral."
}
```

---

## 17. Prediction Horizons & Accuracy Expectations

It is important to be honest about what this system can and cannot do.

| Horizon | Realistic directional accuracy | Notes |
|---|---|---|
| 1h | 55–62% | Short enough that momentum signals have real edge |
| 24h | 52–58% | Noise dominates, sentiment helps at the margins |
| 7d | 50–55% | Barely better than a coin flip for absolute price |

**Key insight:** The goal is not to predict exact prices — it is to quantify *how uncertain* the prediction is. A model that says "I don't know, here's my confidence range and here's why" is more valuable than one that confidently outputs a wrong number.

The P10/P50/P90 outputs, confidence scores, and data quality flags exist precisely to communicate this uncertainty honestly.

---

## 18. Technology Stack Summary

| Layer | Technology | Why | Cost |
|---|---|---|---|
| Streaming ingestion | Redpanda | Kafka-compatible, single binary, fast | Free |
| Batch orchestration | Prefect | Modern, simple, good UI, retry logic | Free |
| Raw storage | MinIO + Parquet | S3-compatible, self-hosted, columnar | Free |
| Data validation | Great Expectations | De-facto standard for data quality | Free |
| Feature engineering | Pandas + `ta` (ta-lib wrapper) | `pandas-ta` has breaking issues with Pandas 2.x; use `ta` library instead (pip: `ta`) or pin `pandas<2.0` | Free |
| Feature store | Feast | Open source, point-in-time joins | Free |
| Online store | Redis | Sub-millisecond feature lookup | Free |
| Model (primary) | TFT via PyTorch Forecasting | State-of-the-art multi-horizon TS | Free |
| Model (fallback) | LightGBM | GPU-accelerated, fast, strong baseline | Free |
| GPU acceleration | PyTorch + CUDA | RTX 5060 Blackwell, CUDA 12.x | Free |
| Hyperparameter tuning | Optuna | Bayesian optimization, better than grid search | Free |
| Experiment tracking | MLflow | De-facto standard, model registry included | Free |
| Model export | ONNX | Fast inference, portable, runtime-agnostic | Free |
| Serving | FastAPI | Fast, type-safe, async, Swagger auto-docs | Free |
| Prediction cache | Redis | Shared with feature store | Free |
| Data monitoring | Evidently AI | Open source, excellent drift reports | Free |
| Infrastructure monitoring | Prometheus + Grafana | Industry standard, free | Free |
| Infrastructure | Docker + Docker Compose | One-command startup | Free |
| Database | PostgreSQL | MLflow backend + prediction logs | Free |
| HTML scraping | trafilatura | Article-focused extraction, handles clutter | Free |
| Sentiment (NLP) | VADER (nltk) | No API key, calibrated for news/social text | Free |
| Summarization | sumy (TextRank) | Extractive, no API key, no paid model | Free |
| Streaming consumer | confluent-kafka (Python) | Reads from Redpanda, pushes to Feast online store | Free |

**Total infrastructure cost: $0.00**

---

## 19. What Makes This Stand Out

Most ML take-home assessments receive submissions that:
- Return random numbers from the model endpoint
- Use hardcoded dummy data for aggregation
- Have no validation, no monitoring, no error handling

This system is different in the following ways:

### 1. Point-in-time correct features
Using Feast prevents data leakage — the single most common reason backtests look good but production fails.

### 2. Honest uncertainty quantification
Returning P10/P50/P90 quantiles instead of a point prediction shows understanding of probabilistic forecasting. Very few engineers implement this.

### 3. Ground truth delay handling
The Label Joiner tracks predictions against actual prices with the correct time offset. This is how you actually measure whether your 24h predictions are accurate — not by testing on historical data.

### 4. Automated feedback loop
The retraining trigger means the system improves itself when market conditions change. This is a production pattern, not an ML project pattern.

### 5. Every endpoint is real
`/aggregate` returns live cross-asset stats. `/scrape` extracts structured content and runs sentiment on it. `/blockchain/balance` queries real chain data across multiple networks. `/risk` computes a multi-factor score with interpretable components.

### 6. One-command deployment
`docker-compose up` starts all 12 services. The evaluator sees a working system, not setup instructions.

### 7. Regime familiarity score
The `regime_familiarity` field in predictions detects when current market conditions are unlike anything in the training data — and warns the user. Almost no production crypto ML systems do this.

---

*End of document. This spec is the foundation for the implementation plan.*
