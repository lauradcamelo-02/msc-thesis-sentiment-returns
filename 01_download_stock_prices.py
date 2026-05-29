"""
01_download_stock_prices.py
Download adjusted close prices from Yahoo Finance for all tickers in the study,
compute daily log returns, and save to processed data.

Run:
    python 03_code/01_download_stock_prices.py
"""

import yfinance as yf
import pandas as pd
import numpy as np

from utils import TICKERS, START_DATE, END_DATE, RAW_DATA, PROCESSED_DATA, log_returns


def main():
    print(f"Downloading prices for {len(TICKERS)} tickers from {START_DATE} to {END_DATE}...")
    # Clear yfinance cache to avoid SQLite "database is locked" errors
    try:
        import yfinance.cache as yfc
        yfc.clear_expired()
    except Exception:
        pass

    raw = yf.download(
        TICKERS,
        start=START_DATE,
        end=END_DATE,
        auto_adjust=False,
        progress=True,
    )

    # Keep only adjusted close
    prices = raw["Adj Close"].copy()
    prices.index.name = "date"

    # Save raw prices
    prices.to_csv(RAW_DATA / "stock_prices_adj_close.csv")
    print(f"Saved raw prices: {prices.shape}")

    # Compute log returns per ticker
    returns = prices.apply(log_returns)

    # Reshape from wide (date × ticker) to long (date, ticker, ret)
    stacked = returns.stack().rename("ret").reset_index()
    # yfinance may label the ticker column "Ticker", "level_1", or the original name
    # — normalise whatever it is to "ticker"
    ticker_col = [c for c in stacked.columns if c.lower() in ("ticker", "level_1")][0]
    long = stacked.rename(columns={ticker_col: "ticker"})
    long["date"] = pd.to_datetime(long["date"])

    # Drop the first row per ticker (NaN due to lag)
    long = long.dropna(subset=["ret"])

    long.to_csv(PROCESSED_DATA / "returns_long.csv", index=False)
    print(f"Saved long-format returns: {long.shape}")

    # Quick sanity check
    print("\nSummary stats by ticker:")
    print(long.groupby("ticker")["ret"].describe().round(4))


if __name__ == "__main__":
    main()
