"""
02_download_ff_factors.py
Download daily Fama-French 3-factor data directly from Kenneth French's data library.
No pandas_datareader dependency — uses requests + zipfile instead.

Run:
    python 03_code/02_download_ff_factors.py
"""

import io
import zipfile

import requests
import pandas as pd

from utils import START_DATE, END_DATE, RAW_DATA, PROCESSED_DATA


FF_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "F-F_Research_Data_Factors_daily_CSV.zip"
)


def fetch_ff_daily() -> pd.DataFrame:
    """Download and parse the FF daily factors CSV from Ken French's website."""
    print(f"Fetching: {FF_URL}")
    response = requests.get(FF_URL, timeout=30)
    response.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
        # There is exactly one CSV inside the zip
        csv_name = [n for n in zf.namelist() if n.endswith(".CSV") or n.endswith(".csv")][0]
        raw_text = zf.read(csv_name).decode("utf-8", errors="replace")

    # The file has a description header before the data block and a footer after it.
    # Data rows start after the first line that looks like a column header (contains "Mkt-RF").
    lines = raw_text.splitlines()
    header_idx = next(i for i, l in enumerate(lines) if "Mkt-RF" in l)

    # Find where the data ends (first blank line after the header)
    data_lines = []
    for line in lines[header_idx:]:
        stripped = line.strip()
        if not stripped:
            break
        data_lines.append(stripped)

    csv_block = "\n".join(data_lines)
    df = pd.read_csv(io.StringIO(csv_block))

    # First column is the date (YYYYMMDD integer), rename it
    df.rename(columns={df.columns[0]: "date"}, inplace=True)
    df["date"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d")

    return df


def main():
    print("Downloading Fama-French 3-factor daily data...")
    ff = fetch_ff_daily()

    # Filter to study window
    mask = (ff["date"] >= START_DATE) & (ff["date"] <= END_DATE)
    ff = ff.loc[mask].copy()

    # Convert percentages to decimals
    factor_cols = [c for c in ff.columns if c != "date"]
    ff[factor_cols] = ff[factor_cols] / 100.0

    # Normalise column names: strip whitespace, lowercase, replace - with _
    ff.columns = [c.strip().lower().replace("-", "_") if c != "date" else c for c in ff.columns]

    out_path = PROCESSED_DATA / "ff_factors_daily.csv"
    ff.to_csv(out_path, index=False)
    print(f"Saved: {out_path}  shape={ff.shape}")
    print(ff.head())
    print(ff.describe().round(4))


if __name__ == "__main__":
    main()
