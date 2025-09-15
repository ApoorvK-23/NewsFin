from __future__ import annotations
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import joblib
from pathlib import Path
from loguru import logger

def build_classifier():
    return Pipeline([
        ("scaler", StandardScaler(with_mean=True, with_std=True)),
        ("clf", LogisticRegression(max_iter=1000, class_weight='balanced', multi_class='auto'))
    ])

def train_and_eval(X: pd.DataFrame, y: pd.Series):
    tscv = TimeSeriesSplit(n_splits=5)
    reports = []
    model = build_classifier()
    for fold, (tr, va) in enumerate(tscv.split(X), 1):
        model.fit(X.iloc[tr], y.iloc[tr])
        preds = model.predict(X.iloc[va])
        rep = classification_report(y.iloc[va], preds, output_dict=True, zero_division=0)
        cm = confusion_matrix(y.iloc[va], preds, labels=[-1,0,1])
        reports.append({"fold":fold, "report":rep, "cm":cm.tolist()})
    # final fit on all
    model.fit(X, y)
    return model, reports

def save_model(model, path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    logger.info(f"Saved model to {path}")

def load_model(path: str | Path):
    return joblib.load(path)