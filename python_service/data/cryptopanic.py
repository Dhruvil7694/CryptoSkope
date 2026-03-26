# python_service/data/cryptopanic.py
import httpx
import math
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
    positive votes -> positive, negative votes -> negative.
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
