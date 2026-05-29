"""
04_google_trends.py
-------------------
Pulls weekly Google Trends search volume for each brand (2018-2022),
forward-fills to daily frequency, and saves to:
    02_data/raw/google_trends_daily.csv

Requirements:
    pip install pytrends pandas

Run this script LOCALLY (not in the sandbox) — once the CSV is saved,
the robustness regression script will pick it up automatically.
"""

import time
import pandas as pd
from pytrends.request import TrendReq

# ── Brand search terms (mapped to tickers) ────────────────────────────────────
BRAND_TERMS = {
    "AAPL":  "Apple",
    "GME":   "GameStop",
    "MCD":   "McDonald's",
    "MSFT":  "Microsoft",
    "NFLX":  "Netflix",
    "NVDA":  "NVIDIA",
    "TSLA":  "Tesla",
}

START_DATE = "2018-01-01"
END_DATE   = "2022-12-31"

# ── Output path (relative to repo root) ───────────────────────────────────────
import os
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_CSV = os.path.join(BASE_DIR, "02_data", "raw", "google_trends_daily.csv")

# ── Pull data ─────────────────────────────────────────────────────────────────
pytrends = TrendReq(hl="en-US", tz=0, timeout=(10, 25))

all_weekly = {}

for ticker, term in BRAND_TERMS.items():
    print(f"Fetching Google Trends for {ticker} ({term})...")
    try:
        pytrends.build_payload(
            kw_list=[term],
            cat=0,
            timeframe=f"{START_DATE} {END_DATE}",
            geo="US",   # US-only to match Reddit r/wallstreetbets audience
        )
        df = pytrends.interest_over_time()

        if df.empty:
            print(f"  WARNING: No data returned for {ticker}. Filling with NaN.")
            all_weekly[ticker] = None
        else:
            series = df[term].rename(ticker)
            all_weekly[ticker] = series
            print(f"  OK — {len(series)} weekly observations.")

        # Be polite to Google's rate limiter
        time.sleep(5)

    except Exception as e:
        print(f"  ERROR for {ticker}: {e}")
        all_weekly[ticker] = None

# ── Combine into one weekly DataFrame ─────────────────────────────────────────
weekly_df = pd.DataFrame({k: v for k, v in all_weekly.items() if v is not None})

# Drop the 'isPartial' column if present (pytrends artefact)
if "isPartial" in weekly_df.columns:
    weekly_df.drop(columns=["isPartial"], inplace=True)

# ── Forward-fill weekly → daily ───────────────────────────────────────────────
# Create a full daily date range and reindex, then forward-fill
daily_index = pd.date_range(start=START_DATE, end=END_DATE, freq="D")
daily_df = weekly_df.reindex(daily_index).ffill()

# Normalise each series to [0, 1] so it's scale-free
# (Google Trends is already a relative 0-100 index within the query window,
#  but normalising makes interaction terms more comparable across firms.)
daily_df_norm = daily_df / 100.0
daily_df_norm.index.name = "date"

# ── Save ──────────────────────────────────────────────────────────────────────
os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
daily_df_norm.to_csv(OUTPUT_CSV)
print(f"\nSaved daily Google Trends data → {OUTPUT_CSV}")
print(f"Shape: {daily_df_norm.shape}")
print(daily_df_norm.head(10))
