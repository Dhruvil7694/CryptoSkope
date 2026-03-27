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
    found: set[str] = set()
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
    meta = trafilatura.extract_metadata(html)
    title_str = meta.title if meta and meta.title else ""
    published_at = meta.date if meta and meta.date else None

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
