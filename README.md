# News-driven Stock Movement Prediction System

End-to-end pipeline to ingest financial news and prices, extract FinBERT sentiment,
align with price moves to label outcomes, and train a classifier that predicts
the probability a stock moves **Up / Neutral / Down** when new news arrives.

## Quickstart

```bash
# 1) Create a virtualenv, then install deps
pip install -r requirements.txt

# 2) Set environment variables for APIs
export NEWSAPI_KEY="YOUR_NEWSAPI_KEY"
# (Optional if you use Polygon etc.)
export POLYGON_API_KEY="YOUR_POLYGON_KEY"

# 3) Run a tiny historical build (AAPL, last 3 days, 30-min horizon)
python -m news_sentiment_model.cli build-dataset --ticker AAPL --days 3 --lookahead-min 30

# 4) Train a model on the dataset produced in ./artifacts/datasets
python -m news_sentiment_model.cli train --dataset-path artifacts/datasets/latest.parquet

# 5) Score new headlines
python -m news_sentiment_model.cli predict --headline "Apple beats earnings; guides higher" --ticker AAPL
```

> Notes
- This reference uses **FinBERT (ProsusAI/finbert)** via HuggingFace Transformers.
- Price source defaults to **yfinance** (free). Swap to Polygon/AlphaVantage in `data_ingest.py` if preferred.
- News source defaults to **NewsAPI**. You can add Finnhub, Alpha Vantage news, or custom vendors by creating a new provider class.

## Repo Layout

```text
news_stock_pred/
├── README.md
├── requirements.txt
└── news_sentiment_model/
    ├── __init__.py
    ├── config.py
    ├── utils.py
    ├── data_ingest.py
    ├── sentiment.py
    ├── labeling.py
    ├── features.py
    ├── modeling.py
    ├── cli.py
    └── schemas.py
```

## Core Ideas

- **Sentiment extraction**: FinBERT returns probabilities `[p_pos, p_neu, p_neg]`.
- **Labeling**: compute forward % return after a lookahead window and bucket to Up/Neutral/Down using thresholds.
- **Features**: FinBERT probabilities + metadata (hour-of-day, source one-hot, rolling volatility, etc.).
- **Model**: Scikit-learn (LogReg/XGBoost alternative) with class_weight='balanced' and proper time-aware splits.
- **Outputs**: Saved model (`artifacts/models/`), dataset (`artifacts/datasets/`), and CLI for build/train/predict.