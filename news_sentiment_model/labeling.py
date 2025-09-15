from __future__ import annotations
import pandas as pd
from datetime import datetime, timedelta, timezone
from loguru import logger
from .config import get_settings

def compute_forward_return_for_news(bars: pd.DataFrame, news_ts: pd.Timestamp, lookahead_min: int) -> float | None:
    if bars.empty:
        return None
    bars['ts'] = pd.to_datetime(bars['ts'], utc=True)
    # Find price at/just after news time and after lookahead
    p0_row = bars[bars['ts'] >= news_ts].head(1)
    p1_row = bars[bars['ts'] >= (news_ts + pd.Timedelta(minutes=lookahead_min))].head(1)
    if p0_row.empty or p1_row.empty:
        return None
    p0 = float(p0_row['close'].iloc[0])
    p1 = float(p1_row['close'].iloc[0])
    if p0 == 0:
        return None
    return (p1 - p0) / p0

def bucket_return_to_label(r: float, up_th: float, down_th: float) -> int:
    if r is None:
        return 0
    if r > up_th:
        return 1
    if r < -down_th:
        return -1
    return 0