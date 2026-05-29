"""
05_sentiment.py
Score Reddit posts with VADER (rule-based) and optionally FinBERT (transformer).
Aggregate into a daily sentiment index per ticker.

Run:
    python 03_code/05_sentiment.py
"""

import pandas as pd
import numpy as np
from tqdm import tqdm

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from utils import PROCESSED_DATA

# Toggle FinBERT (slower). Leave False for quick first pass.
USE_FINBERT = False


def score_vader(texts: pd.Series) -> pd.Series:
    """Return compound VADER score in [-1, 1] for each text."""
    analyzer = SentimentIntensityAnalyzer()
    return texts.fillna("").map(lambda t: analyzer.polarity_scores(t)["compound"])


def score_finbert(texts: pd.Series) -> pd.Series:
    """
    Return FinBERT sentiment score in [-1, 1] (positive prob - negative prob).
    Slow — run on a subset for robustness checks.
    """
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    import torch

    model_name = "ProsusAI/finbert"
    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModelForSequenceClassification.from_pretrained(model_name)
    mdl.eval()

    scores = []
    with torch.no_grad():
        for chunk_start in tqdm(range(0, len(texts), 32), desc="FinBERT"):
            chunk = texts.iloc[chunk_start : chunk_start + 32].fillna("").tolist()
            inputs = tok(chunk, return_tensors="pt", truncation=True, padding=True, max_length=256)
            logits = mdl(**inputs).logits
            probs = torch.softmax(logits, dim=-1).numpy()
            # Label order for ProsusAI/finbert: [positive, negative, neutral]
            s = probs[:, 0] - probs[:, 1]
            scores.extend(s.tolist())
    return pd.Series(scores, index=texts.index)


def main():
    src = PROCESSED_DATA / "reddit_posts.csv"
    posts = pd.read_csv(src, parse_dates=["date"])
    print(f"Loaded {len(posts):,} posts")

    # --- VADER scoring (fast) ---
    print("Scoring with VADER...")
    posts["sent_vader"] = score_vader(posts["text"])

    # --- Optional FinBERT scoring ---
    if USE_FINBERT:
        print("Scoring with FinBERT (slow)...")
        posts["sent_finbert"] = score_finbert(posts["text"])

    # --- Aggregate to daily per ticker ---
    agg = {
        "sent_vader": ["mean", "std", "count"],
    }
    if USE_FINBERT:
        agg["sent_finbert"] = ["mean", "std"]

    daily = posts.groupby(["date", "ticker"]).agg(agg)
    daily.columns = ["_".join(c).strip("_") for c in daily.columns]
    daily = daily.reset_index().rename(columns={"sent_vader_count": "post_count"})

    out = PROCESSED_DATA / "sentiment_daily.csv"
    daily.to_csv(out, index=False)
    print(f"Saved: {out}  shape={daily.shape}")
    print(daily.head())


if __name__ == "__main__":
    main()
