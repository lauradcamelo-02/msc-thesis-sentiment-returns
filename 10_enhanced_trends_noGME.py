"""
10_enhanced_trends_noGME.py
----------------------------
M4-Trends-noGME: the most comprehensive remaining robustness test.

This combines three elements that have never been estimated together:
  1. Google Trends brand proxy   (instead of annual Interbrand)
  2. Full M4 enhanced controls   (idio_vol, log VIX, lagged return)
  3. No-GameStop subsample

The existing specifications cover:
  M3-Trends full        → Google Trends, basic controls, 7 firms
  M3-Trends no-GME      → Google Trends, basic controls, 6 firms   (p = 0.191)
  M4d (Interbrand)      → Interbrand,    M4 controls,   6 firms    (p = 0.067)
  M3-Interbrand no-GME  → Interbrand,    basic controls, 6 firms   (p = 0.752)

This script adds:
  M4-Trends no-GME      → Google Trends, M4 controls,   6 firms    (NEW)

If sent_x_trends is null here, the evidence that H2 is not supported
is conclusive across all brand proxies, sample compositions, and control sets.

Run from the project root:
    python 03_code/10_enhanced_trends_noGME.py

Output:
    04_results/M4_trends_noGME.csv        — full coefficient table
    04_results/M4_trends_noGME_summary.txt — comparison across all 5 specifications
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
TRENDS_CSV  = os.path.join(BASE_DIR, "02_data", "raw", "google_trends_daily.csv")
RESULTS_DIR = os.path.join(BASE_DIR, "04_results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── 1. Load panel ──────────────────────────────────────────────────────────────
print("Loading panel data...")
panel = pd.read_csv(PANEL_CSV, parse_dates=["date"])
panel = panel.sort_values(["ticker", "date"]).reset_index(drop=True)

# ── 2. Load & merge Google Trends ─────────────────────────────────────────────
if not os.path.exists(TRENDS_CSV):
    raise FileNotFoundError(
        f"Google Trends data not found at {TRENDS_CSV}.\n"
        "Run 04_google_trends.py first."
    )

trends_wide = pd.read_csv(TRENDS_CSV, index_col="date", parse_dates=True)
trends_long = trends_wide.reset_index().melt(
    id_vars="date", var_name="ticker", value_name="trends_index"
)
panel = panel.merge(trends_long, on=["date", "ticker"], how="left")
print(f"  Google Trends merged. Panel rows: {len(panel):,}")

# ── 3. Derived columns (mirroring 06_enhanced_analysis.py exactly) ────────────
panel["log_posts"]  = np.log1p(panel["post_count"])
panel["lagged_ret"] = panel.groupby("ticker")["ret"].shift(1)

# FF3 residuals → idiosyncratic volatility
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
    panel.loc[grp.index[mask], "ff3_resid"] = y - X @ beta
    print(f"  {ticker}: {mask.sum()} obs")

panel["idio_vol"] = (
    panel.groupby("ticker")["ff3_resid"]
         .transform(lambda x: x.rolling(window=20, min_periods=10).std())
)

# VIX
print("Downloading VIX...")
try:
    start = panel["date"].min().strftime("%Y-%m-%d")
    end   = panel["date"].max().strftime("%Y-%m-%d")
    vix_raw = yf.download("^VIX", start=start, end=end, progress=False)
    vix_raw = vix_raw[["Close"]].rename(columns={"Close": "vix"}).reset_index()
    vix_raw.columns = ["date", "vix"]
    vix_raw["date"]    = pd.to_datetime(vix_raw["date"]).dt.tz_localize(None)
    vix_raw["log_vix"] = np.log(vix_raw["vix"])
    panel = panel.merge(vix_raw[["date", "log_vix"]], on="date", how="left")
    print("  VIX loaded.")
except Exception as e:
    print(f"  VIX download failed ({e}). Filling with NaN.")
    panel["log_vix"] = np.nan

# ── 4. Standardise — using FULL panel stats for comparability ─────────────────
def standardise(s):
    return (s - s.mean()) / s.std()

panel["log_vix_std"]  = standardise(panel["log_vix"])
panel["idio_vol_std"] = standardise(panel["idio_vol"])

# Standardise Google Trends using full-panel stats (same as 07_robustness_trends_noGME.py)
panel["trends_std"] = standardise(panel["trends_index"])

# ── 5. Interaction terms ──────────────────────────────────────────────────────
panel["sent_x_trends"]   = panel["sent_vader_mean"] * panel["trends_std"]
panel["sent_x_log_vix"]  = panel["sent_vader_mean"] * panel["log_vix_std"]
panel["sent_x_idio_vol"] = panel["sent_vader_mean"] * panel["idio_vol_std"]

# ── 6. Exclude GameStop ───────────────────────────────────────────────────────
no_gme = panel[panel["ticker"] != "GME"].copy()
print(f"\nNo-GME panel: {len(no_gme):,} rows, firms: {sorted(no_gme['ticker'].unique())}")

# ── 7. Define model runner ────────────────────────────────────────────────────
def run_panel_ols(df, exog_cols, label):
    required = ["excess_ret"] + exog_cols
    clean = df.dropna(subset=required).copy().set_index(["ticker", "date"])
    mod = PanelOLS(
        dependent=clean["excess_ret"],
        exog=clean[exog_cols],
        entity_effects=True,
        time_effects=False,
    )
    res = mod.fit(cov_type="clustered", cluster_entity=False, cluster_time=True)
    print(f"\n{'='*64}\n  {label}   (N = {len(clean):,})\n{'='*64}")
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

# ── 8. Run M4-Trends-noGME ────────────────────────────────────────────────────
# Core version: same controls as M4d but with Google Trends instead of Interbrand
EXOG_BASE = [
    "mkt_rf", "smb", "hml",
    "sent_vader_mean", "log_posts", "lagged_ret",
    "log_vix_std", "idio_vol_std",
    "trends_std", "sent_x_trends",
]

# Extended version: also adds VIX and idio_vol sentiment interactions (mirrors M4d structure)
EXOG_EXT = EXOG_BASE + ["sent_x_log_vix", "sent_x_idio_vol"]

result_base = run_panel_ols(no_gme, EXOG_BASE,
    "M4-Trends-noGME (base): Google Trends + M4 controls, no GameStop")

result_ext  = run_panel_ols(no_gme, EXOG_EXT,
    "M4-Trends-noGME (ext): + sentiment x VIX and sentiment x idio_vol interactions")

# ── 9. Save results ───────────────────────────────────────────────────────────
result_base.to_csv(os.path.join(RESULTS_DIR, "M4_trends_noGME.csv"))
result_ext.to_csv(os.path.join(RESULTS_DIR, "M4_trends_noGME_ext.csv"))
print(f"\nSaved M4_trends_noGME.csv and M4_trends_noGME_ext.csv")

# ── 10. Summary comparison across all 5 brand-interaction specifications ──────
KEY_VARS = [
    "sent_vader_mean", "log_posts", "lagged_ret",
    "log_vix_std", "idio_vol_std",
    "trends_std", "sent_x_trends",
    "sent_x_log_vix", "sent_x_idio_vol",
]

def load_prev(csv_name, col="sent_x_trends"):
    """Load a prior result CSV and return (coef, p) for the key variable."""
    path = os.path.join(RESULTS_DIR, csv_name)
    if not os.path.exists(path):
        return None, None
    df = pd.read_csv(path, index_col="Variable")
    if col not in df.index:
        return None, None
    return df.loc[col, "Coefficient"], df.loc[col, "p-value"]

lines = []
lines.append("=" * 80)
lines.append("BRAND MODERATION — COMPLETE 5-SPECIFICATION COMPARISON")
lines.append("Key variable: sent_x_trends / sent_x_brand (interaction coefficient)")
lines.append("=" * 80)

specs = [
    ("M3-Trends (full, 7 firms)",      "robustness_trends_table.csv",       "sent_x_trends"),
    ("M3-Trends no-GME (6 firms)",     "robustness_trends_noGME_table.csv", "sent_x_trends"),
    ("M3-Interbrand no-GME (6 firms)", "robustness_interbrand_noGME_table.csv", "sent_x_brand"),
    ("M4d Interbrand no-GME (6 firms)","M4_noGME.csv",                      "sent_x_brand"),
]

lines.append(f"\n{'Specification':<38} {'Interaction coef':>17} {'p-value':>10} {'Sig':>5}")
lines.append("-" * 75)

for label, csv, var in specs:
    c, p = load_prev(csv, var)
    if c is None:
        lines.append(f"  {label:<36} {'(file not found)':>17}")
    else:
        sig = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else "n.s."
        lines.append(f"  {label:<36} {c:>17.6f} {p:>10.4f} {sig:>5}")

# Add new results
for res, suffix in [(result_base, "(base)"), (result_ext, "(ext) ")]:
    label = f"M4-Trends no-GME {suffix} [NEW]"
    if "sent_x_trends" in res.index:
        c = res.loc["sent_x_trends", "Coefficient"]
        p = res.loc["sent_x_trends", "p-value"]
        sig = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else "n.s."
        lines.append(f"  {label:<36} {c:>17.6f} {p:>10.4f} {sig:>5}")

lines.append("-" * 75)
lines.append("\nR-squared (within) for new models:")
lines.append(f"  M4-Trends-noGME (base): {result_base.attrs['rsq']:.4f}  (N = {result_base.attrs['nobs']:,})")
lines.append(f"  M4-Trends-noGME (ext):  {result_ext.attrs['rsq']:.4f}  (N = {result_ext.attrs['nobs']:,})")
lines.append("\nInterpretation:")
lines.append("  n.s. across all 5 specs → H2 null is robust to brand proxy,")
lines.append("  sample composition, AND control set. Supports non-rejection of null.")
lines.append("  Significant in M4-Trends → marginal M4d result driven by control")
lines.append("  set, not brand proxy choice. Would partially support H2.")
lines.append("=" * 80)

summary_text = "\n".join(lines)
print("\n\n" + summary_text)

summary_path = os.path.join(RESULTS_DIR, "M4_trends_noGME_summary.txt")
with open(summary_path, "w", encoding="utf-8") as f:
    f.write(summary_text)
print(f"\nSummary saved → {summary_path}")
