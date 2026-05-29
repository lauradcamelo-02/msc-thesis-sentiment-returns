"""
08_robustness_interbrand_noGME.py
-----------------------------------
Gap-filler: runs the M3-Interbrand model (FF3 + sentiment + log_posts +
brand_std + sent × brand_std) on BOTH the full 7-firm panel AND the
no-GME subsample, then prints a clean 2x2 comparison table alongside
the already-saved M3-Trends results.

This completes the robustness matrix:

              | Full sample | No-GME
  ------------|-------------|--------
  M3-Trends   |   ✓ done   | ✓ done
  M3-Interbrand|  ✗ gap    | ✗ gap   ← this script fills both

Produces:
    04_results/robustness_interbrand_full_table.csv
    04_results/robustness_interbrand_noGME_table.csv
    Console: 2x2 comparison table

Run AFTER the main pipeline has created 02_data/processed/panel.csv.
"""

import os
import warnings
import numpy as np
import pandas as pd
from linearmodels.panel import PanelOLS

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.makedirs(os.path.join(BASE_DIR, "04_results"), exist_ok=True)

# ── 1. Load core panel ────────────────────────────────────────────────────────
PANEL_CSV = os.path.join(BASE_DIR, "02_data", "processed", "panel.csv")
if not os.path.exists(PANEL_CSV):
    raise FileNotFoundError(
        f"Panel data not found at {PANEL_CSV}.\n"
        "Run the main analysis pipeline first."
    )

panel = pd.read_csv(PANEL_CSV, parse_dates=["date"])

print("Firms in full panel:", sorted(panel["ticker"].unique().tolist()))
print(f"Full panel rows: {len(panel):,}")

# ── 2. Derive variables ───────────────────────────────────────────────────────
# log_posts  — consistent with all other models
panel["log_posts"] = np.log1p(panel["post_count"])

# Standardise brand_value_usd_bn on FULL panel so scale is interpretable
# and coefficients are directly comparable across full vs no-GME samples.
brand_mean = panel["brand_value_usd_bn"].mean()
brand_std_val = panel["brand_value_usd_bn"].std()
panel["brand_std"] = (panel["brand_value_usd_bn"] - brand_mean) / brand_std_val

# Interaction: VADER sentiment × standardised brand equity
panel["sent_x_brand"] = panel["sent_vader_mean"] * panel["brand_std"]

REQUIRED_COLS = [
    "excess_ret", "mkt_rf", "smb", "hml",
    "sent_vader_mean", "log_posts", "brand_std", "sent_x_brand"
]

EXOG_VARS = ["mkt_rf", "smb", "hml", "sent_vader_mean", "log_posts",
             "brand_std", "sent_x_brand"]


def run_m3_interbrand(df: pd.DataFrame, label: str) -> pd.DataFrame:
    """
    Fit M3-Interbrand on the supplied dataframe (already filtered if needed).
    Returns a coefficient DataFrame and prints the summary.
    """
    clean = df.dropna(subset=REQUIRED_COLS).copy()
    clean = clean.set_index(["ticker", "date"])

    print(f"\n{'=' * 65}")
    print(f"M3-INTERBRAND  ({label})")
    print(f"N = {len(clean):,}  |  Firms = {clean.index.get_level_values('ticker').nunique()}")
    print("=" * 65)

    mod = PanelOLS(
        dependent=clean["excess_ret"],
        exog=clean[EXOG_VARS],
        entity_effects=True,   # firm fixed effects
        time_effects=False,
    )
    res = mod.fit(
        cov_type="clustered",
        cluster_entity=False,
        cluster_time=True,     # date-clustered SE — mirrors main analysis
    )
    print(res.summary)

    coef_table = pd.DataFrame({
        "Coefficient": res.params,
        "Std. Error":  res.std_errors,
        "t-stat":      res.tstats,
        "p-value":     res.pvalues,
    })
    coef_table.index.name = "Variable"
    return coef_table


# ── 3. Full-sample M3-Interbrand ──────────────────────────────────────────────
coef_full = run_m3_interbrand(panel, "full sample — all 7 firms")
OUT_FULL = os.path.join(BASE_DIR, "04_results", "robustness_interbrand_full_table.csv")
coef_full.to_csv(OUT_FULL)
print(f"\nSaved → {OUT_FULL}")

# ── 4. No-GME M3-Interbrand ───────────────────────────────────────────────────
panel_noGME = panel[panel["ticker"] != "GME"].copy()
print(f"\nFirms after GME exclusion: {sorted(panel_noGME['ticker'].unique().tolist())}")
print(f"No-GME rows: {len(panel_noGME):,}")

coef_noGME = run_m3_interbrand(panel_noGME, "no-GME subsample — 6 firms")
OUT_NOGME = os.path.join(BASE_DIR, "04_results", "robustness_interbrand_noGME_table.csv")
coef_noGME.to_csv(OUT_NOGME)
print(f"\nSaved → {OUT_NOGME}")

# ── 5. 2x2 comparison table ───────────────────────────────────────────────────
# Load M3-Trends results for cross-moderator comparison
TRENDS_FULL_CSV  = os.path.join(BASE_DIR, "04_results", "robustness_trends_table.csv")
TRENDS_NOGME_CSV = os.path.join(BASE_DIR, "04_results", "robustness_trends_noGME_table.csv")

print("\n" + "=" * 75)
print("ROBUSTNESS MATRIX: Sentiment (sent_vader_mean) — does it predict returns?")
print("=" * 75)
print(f"\n{'Model':<30} {'Coef':>10} {'p-value':>10} {'Sig':>5}")
print("-" * 60)

def row(label, coef_df, var):
    if var in coef_df.index:
        c = coef_df.loc[var, "Coefficient"]
        p = coef_df.loc[var, "p-value"]
        s = "***" if p < 0.01 else ("**" if p < 0.05 else ("*" if p < 0.10 else "n.s."))
        print(f"  {label:<28} {c:>10.6f} {p:>10.4f} {s:>5}")
    else:
        print(f"  {label:<28} {'N/A':>10}")

row("M3-Interbrand (full)",   coef_full,  "sent_vader_mean")
row("M3-Interbrand (no-GME)", coef_noGME, "sent_vader_mean")
if os.path.exists(TRENDS_FULL_CSV):
    tf = pd.read_csv(TRENDS_FULL_CSV, index_col="Variable")
    row("M3-Trends (full)",       tf,          "sent_vader_mean")
if os.path.exists(TRENDS_NOGME_CSV):
    tn = pd.read_csv(TRENDS_NOGME_CSV, index_col="Variable")
    row("M3-Trends (no-GME)",     tn,          "sent_vader_mean")

print("\n" + "=" * 75)
print("ROBUSTNESS MATRIX: Interaction term — does brand moderate sentiment?")
print("=" * 75)
print(f"\n{'Model':<30} {'Interaction var':<18} {'Coef':>10} {'p-value':>10} {'Sig':>5}")
print("-" * 75)

def row2(label, coef_df, var):
    short = var.replace("sent_x_", "sent×")
    if var in coef_df.index:
        c = coef_df.loc[var, "Coefficient"]
        p = coef_df.loc[var, "p-value"]
        s = "***" if p < 0.01 else ("**" if p < 0.05 else ("*" if p < 0.10 else "n.s."))
        print(f"  {label:<30} {short:<18} {c:>10.6f} {p:>10.4f} {s:>5}")
    else:
        print(f"  {label:<30} {short:<18} {'N/A':>10}")

row2("M3-Interbrand (full)",    coef_full,  "sent_x_brand")
row2("M3-Interbrand (no-GME)",  coef_noGME, "sent_x_brand")
if os.path.exists(TRENDS_FULL_CSV):
    row2("M3-Trends (full)",        tf,          "sent_x_trends")
if os.path.exists(TRENDS_NOGME_CSV):
    row2("M3-Trends (no-GME)",      tn,          "sent_x_trends")

print()
print("Interpretation guide:")
print("  Interaction n.s. in all 4 cells → brand moderation null is fully robust.")
print("  Interaction sig. only in no-GME cells → GME suppressed a real effect.")
print("  sent_vader_mean sig. in no-GME → sentiment predicts returns outside meme context.")
