from __future__ import annotations
import os
from pathlib import Path
from typing import Optional, List
import pandas as pd
import typer
from loguru import logger
from datetime import datetime, timezone, timedelta

from .config import get_settings
from .utils import artifacts_subdir
from .data_ingest import fetch_news_newsapi, fetch_bars_for_news_window
from .sentiment import score_headlines
from .labeling import compute_forward_return_for_news, bucket_return_to_label
from .features import assemble_features
from .modeling import train_and_eval, save_model, load_model

app = typer.Typer(add_completion=False, help="News-driven stock movement pipeline CLI")


@app.command()
def build_dataset(ticker: str = typer.Option(..., help="Ticker symbol, e.g., AAPL"),
                  days: int = typer.Option(3, help="How many past days of news to pull"),
                  lookahead_min: int = typer.Option(None, help="Lookahead in minutes for labeling (defaults from settings)")):
    """Build a labeled dataset by fetching news, scoring sentiment, and aligning to future returns."""
    cfg = get_settings()
    if lookahead_min is None:
        lookahead_min = cfg.lookahead_min

    news = fetch_news_newsapi(ticker=ticker, days=days)
    if not news:
        logger.error("No news returned; aborting.")
        raise typer.Exit(1)

    # Score headlines
    scores = score_headlines([n.headline for n in news])
    rows = []
    for n, sc in zip(news, scores):
        hour = n.published_at.astimezone(timezone.utc).hour
        # fetch price window and compute forward return
        bars = fetch_bars_for_news_window(ticker, n.published_at, lookahead_min=lookahead_min)

        # Ensure published_at is a pandas Timestamp with UTC tz
        ts = pd.Timestamp(n.published_at)
        if ts.tz is None:
            ts = ts.tz_localize("UTC")
        else:
            ts = ts.tz_convert("UTC")

        ret = compute_forward_return_for_news(bars, ts, lookahead_min)

        label = bucket_return_to_label(ret, cfg.up_threshold, cfg.down_threshold)
        rows.append({
            'ticker': n.ticker,
            'source': n.source,
            'headline': n.headline,
            'url': n.url,
            'published_at': n.published_at,
            'p_pos': sc['p_pos'],
            'p_neu': sc['p_neu'],
            'p_neg': sc['p_neg'],
            'hour': hour,
            'fwd_return': ret,
            'label': label
        })
    df = pd.DataFrame(rows).sort_values('published_at').reset_index(drop=True)
    outdir = artifacts_subdir(cfg.artifacts_dir, 'datasets')
    outpath = outdir / 'latest.parquet'
    df.to_parquet(outpath, index=False)
    print(outpath)


@app.command()
def train(dataset_path: Path = typer.Option(..., exists=True, help="Path to parquet dataset")):
    """Train a classifier and save the model + fold reports."""
    cfg = get_settings()
    df = pd.read_parquet(dataset_path)
    # Assemble features & labels
    X = assemble_features(df.copy())
    y = df['label'].astype(int)
    model, reports = train_and_eval(X, y)

    # Save artifacts
    outdir = artifacts_subdir(cfg.artifacts_dir, 'models')
    model_path = outdir / 'clf.joblib'
    save_model(model, model_path)

    rep_path = outdir / 'reports.json'
    import json
    rep_path.write_text(json.dumps(reports, indent=2))
    print(model_path)


@app.command()
def predict(headline: str = typer.Option(..., help="News headline to score"),
            ticker: str = typer.Option(..., help="Ticker for feature context"),
            model_path: Path = typer.Option("artifacts/models/clf.joblib", help="Path to trained model")):
    """Score a single headline and emit Up/Neutral/Down probabilities from the trained model."""
    from datetime import datetime, timezone
    # Score headline
    sc = score_headlines([headline])[0]
    hour = datetime.now(timezone.utc).hour
    df = pd.DataFrame([{**sc, 'hour': hour, 'source': 'unknown'}])
    X = assemble_features(df)
    model = load_model(model_path)
    proba = model.predict_proba(X)[0]
    # order of classes from the model
    classes = list(model.classes_)
    out = {int(c): float(p) for c, p in zip(classes, proba)}
    # Map to human labels
    mapping = {-1: 'Down', 0: 'Neutral', 1: 'Up'}
    human = {mapping[c]: out[c] for c in sorted(out)}
    import json
    print(json.dumps(human, indent=2))


if __name__ == "__main__":
    app()