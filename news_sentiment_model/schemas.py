from pydantic import BaseModel, field_validator
from typing import Optional, List
from datetime import datetime

class NewsItem(BaseModel):
    ticker: str
    source: str
    headline: str
    summary: Optional[str] = None
    published_at: datetime
    url: Optional[str] = None

class PriceBar(BaseModel):
    ticker: str
    ts: datetime
    open: float
    high: float
    low: float
    close: float
    volume: Optional[float] = None

class ScoredNews(BaseModel):
    ticker: str
    source: str
    published_at: datetime
    headline: str
    url: Optional[str] = None
    p_pos: float
    p_neu: float
    p_neg: float

    @field_validator('p_pos','p_neu','p_neg')
    @classmethod
    def valid_prob(cls, v):
        assert 0.0 <= v <= 1.0
        return v