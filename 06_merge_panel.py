"""
06_merge_panel.py
Merge returns + Fama-French + sentiment + brand value into a single analysis panel.

Run:
    python 03_code/06_merge_panel.py
"""

import pandas as pd
import numpy as np

from utils import PROCESSED_DATA


def main():
    # Load all sources
    ret = pd.read_csv(PROCESSED_DATA / "returns_long.csv", parse_dates=["date"])
    ff = pd.read_csv(PROCESSED_DATA / "ff_factors_daily.csv", parse_dates=["date"])
    sent = pd.read_csv(PROCESSED_DATA / "sentiment_daily.csv", parse_dates=["date"])
    brand = pd.read_csv(PROCESSED_DATA / "interbrand_panel.csv")

    # Excess returns
    df = ret.merge(ff, on="date", how="inner")
    df["excess_ret"] = df["ret"] - df["rf"]

    # Sentiment (left join: no Reddit chatter that day → NaN, treat as 0 sentiment with 0 posts)
    df = df.merge(sent, on=["date", "ticker"], how="left")
    df["post_count"] = df["post_count"].fillna(0)
    # Optional: treat days with no posts as missing rather than zero sentiment
    df["has_signal"] = (df["post_count"] > 0).astype(int)

    # Brand value (annual; join on year)
    df["year"] = df["date"].dt.year
    df = df.merge(brand[["ticker", "year", "brand_value_usd_bn", "in_interbrand"]],
                  on=["ticker", "year"], how="left")
    df["brand_value_usd_bn"] = df["brand_value_usd_bn"].fillna(0)
    df["in_interbrand"] = df["in_interbrand"].fillna(0).astype(int)

    # Build the high-brand dummy (median split by year)
    df["high_brand"] = (
        df.groupby("year")["brand_value_usd_bn"]
        .transform(lambda s: (s > s[s > 0].median()).astype(int) if (s > 0).any() else 0)
    )

    # Final ordering
    cols = [
        "date", "ticker", "year", "ret", "excess_ret",
        "mkt_rf", "smb", "hml", "rf",
        "sent_vader_mean", "post_count", "has_signal",
        "brand_value_usd_bn", "in_interbrand", "high_brand",
    ]
    cols = [c for c in cols if c in df.columns]
    df = df[cols].sort_values(["ticker", "date"]).reset_index(drop=True)

    out = PROCESSED_DATA / "panel.csv"
    df.to_csv(out, index=False)
    print(f"Saved panel: {out}  shape={df.shape}")
    print(df.head())
    print("\nCoverage check:")
    print(df.groupby("ticker").agg(
        n_obs=("ret", "size"),
        days_with_sentiment=("has_signal", "sum"),
        mean_brand=("brand_value_usd_bn", "mean"),
    ))


if __name__ == "__main__":
    main()
