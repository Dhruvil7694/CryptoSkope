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

MIN_TRAINING_SAMPLES = 200
PREDICTION_CACHE_TTL = 60
COINGECKO_RATE_LIMIT = 8
