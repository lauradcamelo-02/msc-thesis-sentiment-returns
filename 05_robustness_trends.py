"""
05_robustness_trends.py
-----------------------
Robustness check: replaces the annual Interbrand brand equity variable
with daily Google Trends search volume (brand salience proxy) and reruns
the M3 interaction model.

Produces:
    04_results/robustness_trends_table.csv   — coefficient table for M3-Trends
    Console output comparing M3 (Interbrand) vs M3-Trends coefficients

Run AFTER 04_google_trends.py has created google_trends_daily.csv.
"""

import os
import warnings
import numpy as np
import pandas as pd
from linearmodels.panel import PanelOLS

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ── Load core panel (must already exist from main analysis) ───────────────────
PANEL_CSV = os.path.join(BASE_DIR, "02_data", "processed", "panel.csv")
if not os.path.exists(PANEL_CSV):
    raise FileNotFoundError(
        f"Panel data not found at {PANEL_CSV}.\n"
        "Run the main analysis pipeline first to create this file."
    )

panel = pd.read_csv(PANEL_CSV, parse_dates=["date"])

# ── Load Google Trends data ───────────────────────────────────────────────────
TRENDS_CSV = os.path.join(BASE_DIR, "02_data", "raw", "google_trends_daily.csv")
if not os.path.exists(TRENDS_CSV):
    raise FileNotFoundError(
        f"Google Trends data not found at {TRENDS_CSV}.\n"
        "Run 04_google_trends.py first."
    )

trends_wide = pd.read_csv(TRENDS_CSV, index_col="date", parse_dates=True)

# Melt to long format so we can merge on (date, ticker)
trends_long = trends_wide.reset_index().melt(
    id_vars="date", var_name="ticker", value_name="trends_index"
)

# ── Merge trends into panel ───────────────────────────────────────────────────
panel = panel.merge(trends_long, on=["date", "ticker"], how="left")

# Compute log_posts from raw post_count (ln(1 + count))
panel["log_posts"] = np.log1p(panel["post_count"])

# Standardise the trends index (mean 0, std 1) — mirrors what we did with brand_value
trends_mean = panel["trends_index"].mean()
trends_std_val = panel["trends_index"].std()
panel["trends_std"] = (panel["trends_index"] - trends_mean) / trends_std_val

# Interaction: VADER sentiment × standardised trends index
panel["sent_x_trends"] = panel["sent_vader_mean"] * panel["trends_std"]

# Drop rows with missing values in key variables
panel_clean = panel.dropna(
    subset=["excess_ret", "mkt_rf", "smb", "hml",
            "sent_vader_mean", "log_posts", "trends_std", "sent_x_trends"]
).copy()

# ── Set MultiIndex for linearmodels ──────────────────────────────────────────
panel_clean = panel_clean.set_index(["ticker", "date"])

# ── Run M3-Trends: FF3 + sentiment + log_posts + trends + interaction ─────────
print("=" * 60)
print("M3-TRENDS  (Google Trends brand salience as moderator)")
print("=" * 60)

exog_m3t = panel_clean[[
    "mkt_rf", "smb", "hml",
    "sent_vader_mean", "log_posts",
    "trends_std", "sent_x_trends"
]]

mod_m3t = PanelOLS(
    dependent=panel_clean["excess_ret"],
    exog=exog_m3t,
    entity_effects=True,   # firm fixed effects
    time_effects=False,
)

res_m3t = mod_m3t.fit(
    cov_type="clustered",
    cluster_entity=False,
    cluster_time=True,     # date-clustered standard errors (mirrors main analysis)
)

print(res_m3t.summary)

# ── Save coefficient table ────────────────────────────────────────────────────
coef_table = pd.DataFrame({
    "Coefficient": res_m3t.params,
    "Std. Error":  res_m3t.std_errors,
    "t-stat":      res_m3t.tstats,
    "p-value":     res_m3t.pvalues,
})
coef_table.index.name = "Variable"

os.makedirs(os.path.join(BASE_DIR, "04_results"), exist_ok=True)
OUT_CSV = os.path.join(BASE_DIR, "04_results", "robustness_trends_table.csv")
coef_table.to_csv(OUT_CSV)
print(f"\nCoefficient table saved → {OUT_CSV}")

# ── Summary comparison ────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("KEY COMPARISON: Interaction term")
print("=" * 60)
print(f"  M3  (Interbrand):  sent × brand_std")
print(f"  M3T (Trends):      sent × trends_std")
print()

# Try to read M3 Interbrand results if available
M3_CSV = os.path.join(BASE_DIR, "04_results", "m3_coefficients.csv")
if os.path.exists(M3_CSV):
    m3_orig = pd.read_csv(M3_CSV, index_col="Variable")
    if "sent_x_brand" in m3_orig.index:
        orig_coef  = m3_orig.loc["sent_x_brand", "Coefficient"]
        orig_pval  = m3_orig.loc["sent_x_brand", "p-value"]
        print(f"  Interbrand interaction: coef={orig_coef:.6f}, p={orig_pval:.4f}")

trends_coef = coef_table.loc["sent_x_trends", "Coefficient"]
trends_pval = coef_table.loc["sent_x_trends", "p-value"]
print(f"  Trends interaction:    coef={trends_coef:.6f}, p={trends_pval:.4f}")
print()
print("If both p-values > 0.05: brand equity does not moderate sentiment→returns")
print("regardless of whether brand equity is measured as financial value or salience.")
print("This strengthens the null finding in M3.")
