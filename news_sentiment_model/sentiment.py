from __future__ import annotations
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
import torch
from typing import List, Dict
from loguru import logger

_PIPE = None

def _get_pipe():
    global _PIPE
    if _PIPE is None:
        logger.info("Loading FinBERT model (ProsusAI/finbert)...")
        tok = AutoTokenizer.from_pretrained("ProsusAI/finbert")
        mdl = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")
        _PIPE = pipeline("text-classification", model=mdl, tokenizer=tok, return_all_scores=True, truncation=True)
    return _PIPE

def score_headlines(headlines: List[str]) -> List[Dict[str,float]]:
    pipe = _get_pipe()
    results = []
    for out in pipe(headlines):
        # out is list of dicts with 'label' in ['positive','negative','neutral'] and 'score'
        d = {item['label']: float(item['score']) for item in out}
        # Normalize order: p_pos, p_neu, p_neg
        results.append({
            'p_pos': d.get('positive', 0.0),
            'p_neu': d.get('neutral', 0.0),
            'p_neg': d.get('negative', 0.0),
        })
    return results