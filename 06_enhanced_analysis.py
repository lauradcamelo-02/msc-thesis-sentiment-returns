"""
06_enhanced_analysis.py
-----------------------
Enhanced robustness analysis adding three new controls:
  1. log(VIX)          — market-wide uncertainty proxy (downloaded via yfinance)
  2. idio_vol          — firm-level idiosyncratic volatility (rolling 20-day std
                         of FF3 residuals, removes market component so no
                         multicollinearity with mkt_rf / VIX)
  3. lagged_ret        — prior day return (controls for momentum / mean reversion)

Runs four models and saves results:
  M4          — Full 7-firm sample, new controls + brand interaction
  M4_vix      — Full sample, adds sent×log_vix and sent×idio_vol interactions
  M4_noGME    — Excludes GME, new controls + brand interaction
  M4_vix_noGME— Excludes GME, adds sentiment×VIX and sentiment×idio_vol

Output:
  04_results/m4_full.csv
  04_results/m4_vix_full.csv
  04_results/m4_noGME.csv
  04_results/m4_vix_noGME.csv
  04_results/enhanced_summary.txt   — readable comparison table
"""

import os
import warnings
import numpy as np
import pandas as pd
import yfinance as yf
from linearmodels.panel import PanelOLS

warnings.filterwarnings("ignore")

BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PANEL_CSV   = os.path.join(BASE_DIR, "02_data", "processed", "panel.csv")
RESULTS_DIR = os.path.join(BASE_DIR, "04_results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── 1. Load panel ─────────────────────────────────────────────────────────────
print("Loading panel data...")
panel = pd.read_csv(PANEL_CSV, parse_dates=["date"])
panel = panel.sort_values(["ticker", "date"]).reset_index(drop=True)

# ── 2. Compute log_posts ──────────────────────────────────────────────────────
panel["log_posts"] = np.log1p(panel["post_count"])

# ── 3. Lagged return (within firm) ───────────────────────────────────────────
panel["lagged_ret"] = panel.groupby("ticker")["ret"].shift(1)

# ── 4. Idiosyncratic volatility ───────────────────────────────────────────────
# Step 4a: Full-sample FF3 residuals per firm
# Use explicit loop instead of groupby().apply() to avoid pandas 2.x index issues
print("Computing idiosyncratic volatility...")

FF3_COLS = ["mkt_rf", "smb", "hml"]
panel["ff3_resid"] = np.nan

for ticker, grp in panel.groupby("ticker"):
    mask = grp[FF3_COLS + ["excess_ret"]].notna().all(axis=1)
    if mask.sum() < 30:
        continue
    X = np.column_stack([np.ones(mask.sum()), grp.loc[mask, FF3_COLS].values])
    y = grp.loc[mask, "excess_ret"].values
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    panel.loc[grp.index[mask], "ff3_resid"] = resid
    print(f"  {ticker}: {mask.sum()} obs, FF3 residuals computed")

# Step 4b: 20-day rolling std of those residuals = idiosyncratic vol
panel["idio_vol"] = (
    panel.groupby("ticker")["ff3_resid"]
         .transform(lambda x: x.rolling(window=20, min_periods=10).std())
)

# ── 5. Download VIX ───────────────────────────────────────────────────────────
print("Downloading VIX data from Yahoo Finance...")
start = panel["date"].min().strftime("%Y-%m-%d")
end   = panel["date"].max().strftime("%Y-%m-%d")

try:
    vix_raw = yf.download("^VIX", start=start, end=end, progress=False)
    vix_raw = vix_raw[["Close"]].rename(columns={"Close": "vix"}).reset_index()
    vix_raw.columns = ["date", "vix"]
    vix_raw["date"] = pd.to_datetime(vix_raw["date"]).dt.tz_localize(None)
    vix_raw["log_vix"] = np.log(vix_raw["vix"])
    print(f"  VIX downloaded: {len(vix_raw)} trading days")
except Exception as e:
    print(f"  ERROR downloading VIX: {e}")
    print("  Falling back to dummy VIX column (all NaN) — re-run with internet access.")
    vix_raw = pd.DataFrame({"date": panel["date"].unique(), "vix": np.nan, "log_vix": np.nan})

# ── 6. Merge VIX into panel ───────────────────────────────────────────────────
panel = panel.merge(vix_raw[["date", "vix", "log_vix"]], on="date", how="left")

# ── 7. Standardise new continuous variables ───────────────────────────────────
# Standardise BEFORE forming interactions — keeps coefficients comparable
# and reduces multicollinearity between main effects and interaction terms.

def standardise(series):
    return (series - series.mean()) / series.std()

panel["log_vix_std"]  = standardise(panel["log_vix"])
panel["idio_vol_std"] = standardise(panel["idio_vol"])
panel["brand_std"]    = standardise(panel["brand_value_usd_bn"])

# ── 8. Interaction terms ──────────────────────────────────────────────────────
panel["sent_x_brand"]    = panel["sent_vader_mean"] * panel["brand_std"]
panel["sent_x_log_vix"]  = panel["sent_vader_mean"] * panel["log_vix_std"]
panel["sent_x_idio_vol"] = panel["sent_vader_mean"] * panel["idio_vol_std"]

# ── 9. Define model runner ────────────────────────────────────────────────────
def run_panel_ols(df, exog_cols, label):
    """Estimate PanelOLS with firm FE and date-clustered SEs."""
    required = ["excess_ret"] + exog_cols
    clean = df.dropna(subset=required).copy()
    clean = clean.set_index(["ticker", "date"])

    mod = PanelOLS(
        dependent=clean["excess_ret"],
        exog=clean[exog_cols],
        entity_effects=True,
        time_effects=False,
    )
    res = mod.fit(cov_type="clustered", cluster_entity=False, cluster_time=True)

    print(f"\n{'='*64}")
    print(f"  {label}   (N = {len(clean):,})")
    print(f"{'='*64}")
    print(res.summary)

    coef_df = pd.DataFrame({
        "Coefficient": res.params,
        "Std. Error":  res.std_errors,
        "t-stat":      res.tstats,
        "p-value":     res.pvalues,
    })
    coef_df.index.name = "Variable"
    coef_df.attrs["rsq"]   = res.rsquared
    coef_df.attrs["nobs"]  = len(clean)
    coef_df.attrs["label"] = label
    return coef_df

# ── 10. Run all four models ───────────────────────────────────────────────────
BASE_CONTROLS = ["mkt_rf", "smb", "hml", "sent_vader_mean", "log_posts",
                 "lagged_ret", "log_vix_std", "idio_vol_std"]

BRAND_COLS     = BASE_CONTROLS + ["brand_std", "sent_x_brand"]
BRAND_VIX_COLS = BRAND_COLS    + ["sent_x_log_vix", "sent_x_idio_vol"]

full   = panel.copy()
no_gme = panel[panel["ticker"] != "GME"].copy()

results = {}

results["M4"]           = run_panel_ols(full,   BRAND_COLS,     "M4  — Full sample, brand interaction + new controls")
results["M4_vix"]       = run_panel_ols(full,   BRAND_VIX_COLS, "M4b — Full sample, + VIX & idio_vol interactions")
results["M4_noGME"]     = run_panel_ols(no_gme, BRAND_COLS,     "M4c — No GME, brand interaction + new controls")
results["M4_vix_noGME"] = run_panel_ols(no_gme, BRAND_VIX_COLS, "M4d — No GME, + VIX & idio_vol interactions")

# ── 11. Save individual CSV tables ────────────────────────────────────────────
for key, df in results.items():
    path = os.path.join(RESULTS_DIR, f"{key}.csv")
    df.to_csv(path)
    print(f"\nSaved: {path}")

# ── 12. Build readable summary comparison ────────────────────────────────────
KEY_VARS = [
    "sent_vader_mean", "log_posts", "lagged_ret",
    "log_vix_std", "idio_vol_std",
    "brand_std", "sent_x_brand",
    "sent_x_log_vix", "sent_x_idio_vol",
]

summary_lines = []
summary_lines.append("=" * 80)
summary_lines.append("ENHANCED ANALYSIS — COEFFICIENT SUMMARY")
summary_lines.append("Key variables only (FF3 factors omitted for brevity)")
summary_lines.append("=" * 80)
summary_lines.append(f"{'Variable':<22}  {'M4':>14}  {'M4b':>14}  {'M4c (noGME)':>14}  {'M4d (noGME+)':>14}")
summary_lines.append("-" * 80)

for var in KEY_VARS:
    row = f"{var:<22}"
    for key in ["M4", "M4_vix", "M4_noGME", "M4_vix_noGME"]:
        df = results[key]
        if var in df.index:
            coef = df.loc[var, "Coefficient"]
            pval = df.loc[var, "p-value"]
            stars = "***" if pval < 0.01 else "**" if pval < 0.05 else "*" if pval < 0.10 else ""
            cell = f"{coef:+.4f}{stars}"
        else:
            cell = "—"
        row += f"  {cell:>14}"
    summary_lines.append(row)

summary_lines.append("-" * 80)
summary_lines.append("Significance: *** p<0.01  ** p<0.05  * p<0.10")
summary_lines.append("")

# R-squared row
rsq_row = f"{'R-squared (within)':<22}"
for key in ["M4", "M4_vix", "M4_noGME", "M4_vix_noGME"]:
    rsq = results[key].attrs.get("rsq", float("nan"))
    rsq_row += f"  {rsq:>14.4f}"
summary_lines.append(rsq_row)

nobs_row = f"{'N (observations)':<22}"
for key in ["M4", "M4_vix", "M4_noGME", "M4_vix_noGME"]:
    nobs = results[key].attrs.get("nobs", 0)
    nobs_row += f"  {nobs:>14,}"
summary_lines.append(nobs_row)
summary_lines.append("=" * 80)

summary_text = "\n".join(summary_lines)
print("\n\n" + summary_text)

summary_path = os.path.join(RESULTS_DIR, "enhanced_summary.txt")
with open(summary_path, "w") as f:
    f.write(summary_text)
print(f"\nSummary table saved → {summary_path}")
