from pathlib import Path
from loguru import logger

def ensure_dir(p: str | Path) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p

def artifacts_subdir(root: str, *parts: str) -> Path:
    d = ensure_dir(Path(root).joinpath(*parts))
    logger.info(f"Using artifacts dir: {d}")
    return d