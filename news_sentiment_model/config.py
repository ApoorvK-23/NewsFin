from pydantic import BaseModel
from typing import Optional

class Settings(BaseModel):
    newsapi_key: Optional[str] = None
    polygon_api_key: Optional[str] = None
    lookahead_min: int = 30
    up_threshold: float = 0.01   # 1%
    down_threshold: float = 0.01 # -1%
    artifacts_dir: str = "artifacts"

def get_settings() -> Settings:
    import os
    return Settings(
        newsapi_key=os.getenv("NEWSAPI_KEY"),
        polygon_api_key=os.getenv("POLYGON_API_KEY"),
    )