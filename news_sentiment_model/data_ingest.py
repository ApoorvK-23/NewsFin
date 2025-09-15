from __future__ import annotations
from typing import List, Optional
from datetime import datetime, timedelta, timezone

import pandas as pd
import yfinance as yf
from dateutil import tz
from loguru import logger
from .schemas import NewsItem, PriceBar
from .config import get_settings

# ---------- NEWS PROVIDER (NewsAPI) ----------
def fetch_news_newsapi(ticker: str, days: int = 3, language: str = "en") -> List[NewsItem]:
    """Fetch headlines mentioning the ticker from NewsAPI.
    Requires env var NEWSAPI_KEY.
    """
    import os
    from newsapi import NewsApiClient
    from datetime import timezone, timedelta, datetime
    from loguru import logger

    key = os.getenv("NEWSAPI_KEY")
    if not key:
        raise RuntimeError("NEWSAPI_KEY is not set. Please export NEWSAPI_KEY.")
    client = NewsApiClient(api_key=key)

    to_dt = datetime.now(timezone.utc)
    from_dt = to_dt - timedelta(days=days)

    # NewsAPI expects either YYYY-MM-DD or YYYY-MM-DDTHH:MM:SS (NO microseconds, NO timezone)
    fmt = "%Y-%m-%dT%H:%M:%S"
    from_str = from_dt.strftime(fmt)
    to_str   = to_dt.strftime(fmt)

    query = f"{ticker} OR {ticker} stock"
    logger.info(f"Querying NewsAPI: '{query}' from {from_str} to {to_str}")

    all_articles = []
    page = 1
    page_size = 100

    # Free plan: only fetch the first page (max 100 results)
    res = client.get_everything(
        q=query,
        language=language,
        from_param=from_str,
        to=to_str,
        sort_by='publishedAt',
        page_size=100,
        page=1,
    )

    if res.get("status") != "ok":
        raise RuntimeError(f"NewsAPI error: {res.get('message')}")

    all_articles = res.get("articles", [])


    items: List[NewsItem] = []
    for a in all_articles:
        try:
            # 'publishedAt' is ISO8601 with Z; handle robustly
            ts = a.get('publishedAt')
            if not ts:
                continue
            # Remove trailing Z, parse as UTC
            ts = ts.replace('Z', '+00:00')
            published_at = datetime.fromisoformat(ts)
        except Exception:
            continue

        items.append(NewsItem(
            ticker=ticker,
            source=(a.get('source') or {}).get('name') or 'unknown',
            headline=a.get('title') or '',
            summary=a.get('description'),
            published_at=published_at,
            url=a.get('url')
        ))

    logger.info(f"Fetched {len(items)} articles from NewsAPI for {ticker}")
    return items


# ---------- PRICE PROVIDER (yfinance) ----------
def fetch_intraday_bars_yf(ticker: str, start: datetime, end: datetime, interval: str = "5m") -> pd.DataFrame:
    """Fetch intraday bars with yfinance and return a DataFrame with tz-aware UTC index."""
    df = yf.download(ticker, start=start, end=end, interval=interval, progress=False, auto_adjust=True)
    if df.empty:
        logger.warning(f"No price data from yfinance for {ticker} in {start}..{end}")
        return df
    df = df.rename(columns=str.lower)
    # Ensure tz-aware
    if df.index.tz is None:
        df.index = df.index.tz_localize('UTC')
    else:
        df.index = df.index.tz_convert('UTC')
    df = df.reset_index().rename(columns={'index':'ts'})
    df['ticker'] = ticker
    df = df[['ticker','ts','open','high','low','close','volume']]
    return df

def fetch_bars_for_news_window(ticker: str, news_ts: datetime, lookahead_min: int = 30, pad_minutes: int = 60) -> pd.DataFrame:
    """Grab bars from 1h before news to lookahead+pad after to compute returns robustly."""
    start = (news_ts - timedelta(minutes=pad_minutes)).astimezone(timezone.utc)
    end = (news_ts + timedelta(minutes=lookahead_min + pad_minutes)).astimezone(timezone.utc)
    return fetch_intraday_bars_yf(ticker, start, end, interval="1m")