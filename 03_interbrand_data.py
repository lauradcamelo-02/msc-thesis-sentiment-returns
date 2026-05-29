"""
03_interbrand_data.py
Load Interbrand Best Global Brands data (manually compiled from
https://interbrand.com/best-global-brands/<year>/).

You compile the raw CSV by hand from the Interbrand website. The file should be:
    02_data/raw/interbrand_2018_2022.csv

Expected columns:
    year, ticker, company, rank, brand_value_usd_bn

This script just loads and validates it.
"""

import pandas as pd

from utils import TICKERS, RAW_DATA, PROCESSED_DATA


def main():
    src = RAW_DATA / "interbrand_2018_2022.csv"
    if not src.exists():
        raise FileNotFoundError(
            f"Build the file first: {src}\n"
            "Manually copy the Interbrand rankings 2018-2022 for the 10 tickers in TICKERS."
        )

    df = pd.read_csv(src)

    # Validate
    required = {"year", "ticker", "company", "rank", "brand_value_usd_bn"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Coerce types
    df["year"] = df["year"].astype(int)
    df["rank"] = df["rank"].astype(int)
    df["brand_value_usd_bn"] = df["brand_value_usd_bn"].astype(float)

    # Add an indicator for whether a firm is in Interbrand that year
    df["in_interbrand"] = 1

    # For tickers not present in a given year, create explicit zero/NA rows
    full_grid = pd.MultiIndex.from_product(
        [TICKERS, sorted(df["year"].unique())], names=["ticker", "year"]
    ).to_frame(index=False)
    df_full = full_grid.merge(df, on=["ticker", "year"], how="left")
    df_full["in_interbrand"] = df_full["in_interbrand"].fillna(0).astype(int)
    df_full["brand_value_usd_bn"] = df_full["brand_value_usd_bn"].fillna(0)

    out = PROCESSED_DATA / "interbrand_panel.csv"
    df_full.to_csv(out, index=False)
    print(f"Saved: {out}  shape={df_full.shape}")
    print(df_full.head(15))


if __name__ == "__main__":
    main()
