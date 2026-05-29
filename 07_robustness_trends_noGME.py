"""
07_robustness_trends_noGME.py
------------------------------
Robustness check: M3-Trends model re-run on the no-GameStop subsample.

This script reproduces the Google Trends interaction model (M3-Trends) after
excluding GameStop (GME) — the structural outlier that accounts for ~75 % of
all Reddit posts in the panel.  Comparing the full-sample M3-Trends result
(05_robustness_trends.py) with this no-GME version allows us to determine
whether the null finding on the brand-salience moderation is driven by
GameStop's extreme post volume rather than a genuine absence of effect.

Produces:
    04_results/robustness_trends_noGME_table.csv  — coefficient table
    Console comparison of M3-Trends (full) vs M3-Trends (no-GME)

Run AFTER:
    04_google_trends.py   → 02_data/raw/google_trends_daily.csv
    05_robustness_trends.py → 04_results/robustness_trends_table.csv
"""

import os
import warnings
import numpy as np
import pandas as pd
from linearmodels.panel import PanelOLS

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ── 1. Load core panel ────────────────────────────────────────────────────────
PANEL_CSV = os.path.join(BASE_DIR, "02_data", "processed", "panel.csv")
if not os.path.exists(PANEL_CSV):
    raise FileNotFoundError(
        f"Panel data not found at {PANEL_CSV}.\n"
        "Run the main analysis pipeline first to create this file."
    )

panel = pd.read_csv(PANEL_CSV, parse_dates=["date"])

print("Firms in full panel:", sorted(panel["ticker"].unique().tolist()))
print(f"Full panel rows: {len(panel):,}")

# ── 2. Load & merge Google Trends data ───────────────────────────────────────
TRENDS_CSV = os.path.join(BASE_DIR, "02_data", "raw", "google_trends_daily.csv")
if not os.path.exists(TRENDS_CSV):
    raise FileNotFoundError(
        f"Google Trends data not found at {TRENDS_CSV}.\n"
        "Run 04_google_trends.py first."
    )

trends_wide = pd.read_csv(TRENDS_CSV, index_col="date", parse_dates=True)

# Melt wide → long so we can merge on (date, ticker)
trends_long = trends_wide.reset_index().melt(
    id_vars="date", var_name="ticker", value_name="trends_index"
)

panel = panel.merge(trends_long, on=["date", "ticker"], how="left")

# ── 3. Compute derived variables on FULL panel before subsetting ──────────────
# log_posts = ln(1 + post_count)   ← prevents log(0) for zero-post days
panel["log_posts"] = np.log1p(panel["post_count"])

# Standardise trends index using FULL-panel statistics so the scale is
# identical to the full-sample M3-Trends, enabling direct coefficient comparison.
trends_mean_full = panel["trends_index"].mean()
trends_std_full  = panel["trends_index"].std()
panel["trends_std"] = (panel["trends_index"] - trends_mean_full) / trends_std_full

# Interaction: VADER sentiment × standardised trends index
panel["sent_x_trends"] = panel["sent_vader_mean"] * panel["trends_std"]

# ── 4. Exclude GameStop ───────────────────────────────────────────────────────
panel_noGME = panel[panel["ticker"] != "GME"].copy()

print(f"\nFirms after GME exclusion: {sorted(panel_noGME['ticker'].unique().tolist())}")
print(f"No-GME panel rows: {len(panel_noGME):,}")
gme_share = (panel["ticker"] == "GME").sum() / len(panel) * 100
print(f"GME rows removed: {(panel['ticker'] == 'GME').sum():,} ({gme_share:.1f}% of full panel)")

# ── 5. Drop rows with missing values in required columns ─────────────────────
REQUIRED_COLS = [
    "excess_ret", "mkt_rf", "smb", "hml",
    "sent_vader_mean", "log_posts", "trends_std", "sent_x_trends"
]

panel_clean = panel_noGME.dropna(subset=REQUIRED_COLS).copy()
print(f"\nObservations after dropna: {len(panel_clean):,}")

# ── 6. Set MultiIndex for linearmodels ───────────────────────────────────────
panel_clean = panel_clean.set_index(["ticker", "date"])

# ── 7. Run M3-Trends (no-GME) ─────────────────────────────────────────────────
print("\n" + "=" * 65)
print("M3-TRENDS (no-GME)  —  Google Trends moderator, GME excluded")
print("=" * 65)

exog_vars = panel_clean[[
    "mkt_rf", "smb", "hml",
    "sent_vader_mean", "log_posts",
    "trends_std", "sent_x_trends"
]]

mod = PanelOLS(
    dependent=panel_clean["excess_ret"],
    exog=exog_vars,
    entity_effects=True,   # firm fixed effects absorb time-invariant heterogeneity
    time_effects=False,
)

res = mod.fit(
    cov_type="clustered",
    cluster_entity=False,
    cluster_time=True,     # date-clustered SE, consistent with main analysis
)

print(res.summary)

# ── 8. Save coefficient table ─────────────────────────────────────────────────
coef_table = pd.DataFrame({
    "Coefficient": res.params,
    "Std. Error":  res.std_errors,
    "t-stat":      res.tstats,
    "p-value":     res.pvalues,
})
coef_table.index.name = "Variable"

os.makedirs(os.path.join(BASE_DIR, "04_results"), exist_ok=True)
OUT_CSV = os.path.join(BASE_DIR, "04_results", "robustness_trends_noGME_table.csv")
coef_table.to_csv(OUT_CSV)
print(f"\nCoefficient table saved → {OUT_CSV}")

# ── 9. Side-by-side comparison with full-sample M3-Trends ─────────────────────
print("\n" + "=" * 65)
print("COMPARISON: M3-Trends (full sample) vs M3-Trends (no-GME)")
print("=" * 65)

FULL_CSV = os.path.join(BASE_DIR, "04_results", "robustness_trends_table.csv")
if os.path.exists(FULL_CSV):
    full_res = pd.read_csv(FULL_CSV, index_col="Variable")
    print(f"\n{'Variable':<22} {'Full (coef)':>12} {'Full (p)':>10}  {'No-GME (coef)':>14} {'No-GME (p)':>11}")
    print("-" * 75)
    for var in ["sent_vader_mean", "trends_std", "sent_x_trends"]:
        if var in full_res.index and var in coef_table.index:
            fc  = full_res.loc[var, "Coefficient"]
            fp  = full_res.loc[var, "p-value"]
            nc  = coef_table.loc[var, "Coefficient"]
            np_ = coef_table.loc[var, "p-value"]
            sig_full  = "***" if fp  < 0.01 else ("**" if fp  < 0.05 else ("*" if fp  < 0.10 else ""))
            sig_noGME = "***" if np_ < 0.01 else ("**" if np_ < 0.05 else ("*" if np_ < 0.10 else ""))
            print(f"{var:<22} {fc:>12.6f} {fp:>9.4f}{sig_full:<2}  {nc:>14.6f} {np_:>10.4f}{sig_noGME}")
else:
    print("  (Full-sample results not found — run 05_robustness_trends.py first.)")
    print(f"\n  No-GME  sent_x_trends: coef={coef_table.loc['sent_x_trends','Coefficient']:.6f}, "
          f"p={coef_table.loc['sent_x_trends','p-value']:.4f}")

print()
print("Interpretation guide:")
print("  If sent_x_trends p > 0.05 in both models → null interaction holds")
print("    regardless of GameStop's inclusion: the result is not GME-driven.")
print("  If sent_x_trends p < 0.05 only in no-GME → GameStop suppressed the")
print("    effect; brand salience moderates sentiment for non-meme stocks.")
print("  If sent_vader_mean becomes significant in no-GME → baseline sentiment")
print("    effect exists outside the meme-stock context.")
