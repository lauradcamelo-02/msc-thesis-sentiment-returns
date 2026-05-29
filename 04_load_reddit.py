"""
04_load_reddit.py
Load the uploaded Reddit dataset, which comes in TWO files:

  posts.csv         — one row per Reddit post:
                      id, created_utc, subreddit, author, title, selftext, permalink, url

  stock_index.csv   — mapping of post IDs to tickers (many-to-many; one post may
                      mention several tickers):
                      id, stock_symbol, created_utc

Steps:
  1. Stream stock_index.csv; keep only rows whose stock_symbol is in our 7-ticker universe.
  2. Build a dict {post_id -> [tickers]}.
  3. Stream posts.csv in chunks; for each post id that appears in the dict,
     emit one row per (post, ticker) with cleaned text.
  4. Filter to the 2018-2022 window and apply quality filters.
  5. Save the result to processed/reddit_posts.csv.

This streaming approach is necessary because posts.csv is ~700MB.

Run:
    python 03_code/04_load_reddit.py
"""

import pandas as pd
import numpy as np
from collections import defaultdict
from tqdm import tqdm

from utils import (
    TICKERS, START_DATE, END_DATE,
    POSTS_PATH, STOCK_INDEX_PATH, SUBSCRIBERS_PATH,
    PROCESSED_DATA,
)


def build_id_to_tickers() -> dict:
    """Read stock_index.csv and build {post_id: [TICKER, ...]} for our universe."""
    tickers_lc = {t.lower() for t in TICKERS}
    id_to_tickers = defaultdict(list)

    print(f"Reading {STOCK_INDEX_PATH.name} ...")
    chunks = pd.read_csv(STOCK_INDEX_PATH, chunksize=200_000)
    for chunk in chunks:
        sel = chunk[chunk["stock_symbol"].isin(tickers_lc)]
        for pid, sym in zip(sel["id"], sel["stock_symbol"]):
            id_to_tickers[pid].append(sym.upper())

    print(f"  -> {len(id_to_tickers):,} unique posts mention at least one universe ticker")
    return dict(id_to_tickers)


def stream_posts(id_to_tickers: dict) -> pd.DataFrame:
    """Stream posts.csv and keep only rows whose id is in id_to_tickers."""
    print(f"Streaming {POSTS_PATH.name} ...")
    rows = []
    chunks = pd.read_csv(
        POSTS_PATH,
        chunksize=100_000,
        usecols=["id", "created_utc", "subreddit", "title", "selftext"],
        dtype={"id": str, "subreddit": str, "title": str, "selftext": str},
    )

    for chunk in tqdm(chunks, desc="posts.csv chunks"):
        sel = chunk[chunk["id"].isin(id_to_tickers)].copy()
        if sel.empty:
            continue
        sel["text"] = (sel["title"].fillna("") + " " + sel["selftext"].fillna("")).str.strip()
        sel["date"] = pd.to_datetime(sel["created_utc"], unit="s").dt.normalize()
        for _, r in sel.iterrows():
            for tk in id_to_tickers[r["id"]]:
                rows.append({
                    "post_id": r["id"],
                    "date": r["date"],
                    "ticker": tk,
                    "subreddit": r["subreddit"],
                    "text": r["text"],
                })
    return pd.DataFrame(rows)


def main():
    # 1. Filter mapping to universe
    id_to_tickers = build_id_to_tickers()

    # 2. Stream posts and emit (post, ticker) rows
    posts = stream_posts(id_to_tickers)
    print(f"\nRaw rows after extraction: {len(posts):,}")

    # 3. Window + quality filters
    posts = posts[(posts["date"] >= START_DATE) & (posts["date"] <= END_DATE)]
    posts = posts[posts["text"].str.len() >= 20]
    posts = posts.drop_duplicates(subset=["post_id", "ticker"])
    print(f"After filters:             {len(posts):,}")

    # 4. Optional: attach subreddit subscriber counts for weighting (cf. attention)
    if SUBSCRIBERS_PATH.exists():
        subs = pd.read_csv(SUBSCRIBERS_PATH)
        posts = posts.merge(subs, on="subreddit", how="left")
        posts["subscribers"] = posts["subscribers"].fillna(0).astype(int)

    # 5. Save
    out = PROCESSED_DATA / "reddit_posts.csv"
    posts.to_csv(out, index=False)
    print(f"\nSaved: {out}  shape={posts.shape}")
    print("\nPosts per ticker:")
    print(posts.groupby("ticker").size().sort_values(ascending=False))
    print("\nTop 10 subreddits:")
    print(posts.groupby("subreddit").size().sort_values(ascending=False).head(10))


if __name__ == "__main__":
    main()
