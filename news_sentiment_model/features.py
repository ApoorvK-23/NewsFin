from __future__ import annotations
import pandas as pd
import numpy as np

def assemble_features(df: pd.DataFrame) -> pd.DataFrame:
    """Assumes df has columns: p_pos, p_neu, p_neg, source, hour, vix(optional), etc.
    Returns a feature matrix with one-hot encoded 'source' and numeric columns untouched.
    """
    feat_cols = ['p_pos','p_neu','p_neg','hour']
    for c in feat_cols:
        if c not in df.columns:
            df[c] = 0.0 if c != 'hour' else 0
    # One-hot for source (cap to top N to avoid explosion)
    top_sources = df['source'].value_counts().head(10).index if 'source' in df.columns else []
    for s in top_sources:
        df[f'source__{s}'] = (df['source'] == s).astype(int)
    # Drop original text columns
    return df[[c for c in df.columns if c in feat_cols or c.startswith('source__')]].astype(float)