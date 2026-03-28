# python_service/cache.py
import json
import logging
from typing import Any

from config import PREDICTION_CACHE_TTL, REDIS_URL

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
        logger.warning("Redis get failed: %s", e)
        return None


async def cache_set(key: str, value: Any, ttl: int = PREDICTION_CACHE_TTL) -> None:
    if not _redis_available:
        return
    try:
        await _redis_client.setex(key, ttl, json.dumps(value))
    except Exception as e:
        logger.warning("Redis set failed: %s", e)


async def cache_ping() -> bool:
    if not _redis_available:
        return False
    try:
        await _redis_client.ping()
        return True
    except Exception:
        return False
