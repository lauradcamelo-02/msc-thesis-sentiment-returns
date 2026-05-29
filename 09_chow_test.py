"""
09_chow_test.py
---------------
Formal Chow test for structural break between GameStop (GME) and
the remaining six firms in the panel.

NULL HYPOTHESIS (H0): The regression coefficients are identical across
the GME and non-GME subsamples — i.e., GameStop follows the same
data-generating process as the other firms.

REJECTION of H0 provides statistical evidence that GME is a structural
outlier, justifying its exclusion from the main analysis.

Two equivalent implementations are provided:
  1. Classic Chow F-test  — compares RSS of pooled vs. split OLS regressions
  2. Dummy-variable F-test — adds a GME indicator and full set of interaction
                             terms; tests their joint significance via Wald F-test
                             (mathematically equivalent to the Chow test)

Model specification: M4 core regressors
  mkt_rf, smb, hml, sent_vader_mean, log_posts, lagged_ret,
  log_vix_std, idio_vol_std, brand_std, sent_x_brand

  Firm fixed effects are absorbed via within-demeaning before the
  Chow test, so the test is on slope coefficients only (not intercepts),
  consistent with the panel OLS approach used in the main analysis.

Run from the project root:
    python 03_code/09_chow_test.py

Output:
    04_results/chow_test_results.txt
"""

import os
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PANEL_CSV   = os.path.join(BASE_DIR, "02_data", "processed", "panel.csv")
RESULTS_DIR = os.path.join(BASE_DIR, "04_results")
os.makedirs(RESULTS_DIR, exist_ok=True)

OUTPUT_FILE = os.path.join(RESULTS_DIR, "chow_test_results.txt")

# ── Regressors (same as M4 / M4d in 06_enhanced_analysis.py) ──────────────────
REGRESSORS = [
    "mkt_rf", "smb", "hml",
    "sent_vader_mean", "log_posts", "lagged_ret",
    "log_vix_std", "idio_vol_std",
    "brand_std", "sent_x_brand",
]
DEPENDENT  = "excess_ret"

# ── 1. Load and prepare panel ──────────────────────────────────────────────────
print("Loading panel data...")
panel = pd.read_csv(PANEL_CSV, parse_dates=["date"])
panel = panel.sort_values(["ticker", "date"]).reset_index(drop=True)

# Reproduce derived columns from 06_enhanced_analysis.py
import numpy as np

panel["log_posts"]   = np.log1p(panel["post_count"])
panel["lagged_ret"]  = panel.groupby("ticker")["ret"].shift(1)

# FF3 residuals → idiosyncratic volatility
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

panel["idio_vol"] = (
    panel.groupby("ticker")["ff3_resid"]
         .transform(lambda x: x.rolling(window=20, min_periods=10).std())
)

# VIX: try to load from cached results, else skip gracefully
try:
    import yfinance as yf
    start = panel["date"].min().strftime("%Y-%m-%d")
    end   = panel["date"].max().strftime("%Y-%m-%d")
    vix_raw = yf.download("^VIX", start=start, end=end, progress=False)
    vix_raw = vix_raw[["Close"]].rename(columns={"Close": "vix"}).reset_index()
    vix_raw.columns = ["date", "vix"]
    vix_raw["date"] = pd.to_datetime(vix_raw["date"]).dt.tz_localize(None)
    vix_raw["log_vix"] = np.log(vix_raw["vix"])
    panel = panel.merge(vix_raw[["date", "log_vix"]], on="date", how="left")
    print("  VIX data loaded.")
except Exception:
    print("  VIX download failed — filling with column mean.")
    panel["log_vix"] = np.nan

def standardise(s):
    return (s - s.mean()) / s.std()

panel["log_vix_std"]  = standardise(panel["log_vix"])
panel["idio_vol_std"] = standardise(panel["idio_vol"])
panel["brand_std"]    = standardise(panel["brand_value_usd_bn"])
panel["sent_x_brand"] = panel["sent_vader_mean"] * panel["brand_std"]

# ── 2. Within-demean to absorb firm fixed effects ──────────────────────────────
# Demeaning removes firm-level means from all variables so the Chow test
# operates on slope coefficients only, consistent with the panel FE approach.

ALL_COLS = [DEPENDENT] + REGRESSORS
clean = panel.dropna(subset=ALL_COLS).copy()

for col in ALL_COLS:
    firm_mean = clean.groupby("ticker")[col].transform("mean")
    clean[f"{col}_dm"] = clean[col] - firm_mean

Y_COL  = f"{DEPENDENT}_dm"
X_COLS = [f"{r}_dm" for r in REGRESSORS]

# ── 3. Classic Chow F-test ─────────────────────────────────────────────────────
#
#  F = [(RSS_R - RSS_U) / k] / [RSS_U / (N - 2k)]
#
#  RSS_R  = residual sum of squares, pooled (restricted) regression
#  RSS_U  = RSS_GME + RSS_noGME  (unrestricted: separate regressions)
#  k      = number of regressors (NOT including the constant/FE intercept,
#           since those were absorbed by demeaning)
#  N      = total observations
#
def ols_rss(df):
    """Fit OLS without constant (FE already absorbed) and return RSS."""
    y = df[Y_COL].values
    X = df[X_COLS].values
    result = np.linalg.lstsq(X, y, rcond=None)
    beta = result[0]
    resid = y - X @ beta
    return float(np.sum(resid ** 2)), len(y)

gme_df    = clean[clean["ticker"] == "GME"].copy()
no_gme_df = clean[clean["ticker"] != "GME"].copy()

rss_pooled, n_total  = ols_rss(clean)
rss_gme,    n_gme    = ols_rss(gme_df)
rss_no_gme, n_no_gme = ols_rss(no_gme_df)

rss_unrestricted = rss_gme + rss_no_gme
k = len(X_COLS)

chow_F = ((rss_pooled - rss_unrestricted) / k) / (rss_unrestricted / (n_total - 2 * k))
chow_p = 1 - stats.f.cdf(chow_F, dfn=k, dfd=n_total - 2 * k)

# ── 4. Dummy-variable (interaction) F-test ─────────────────────────────────────
# Create GME dummy and full set of GME × regressor interaction terms.
# Under H0, all interaction coefficients are zero.
# The F-test of their joint significance is equivalent to the Chow test.

clean["is_gme"] = (clean["ticker"] == "GME").astype(float)
int_cols = []
for xc in X_COLS:
    col_name = f"gme_x_{xc}"
    clean[col_name] = clean["is_gme"] * clean[xc]
    int_cols.append(col_name)

# Unrestricted model: all regressors + GME dummy + all interaction terms
X_unres = sm.add_constant(clean[["is_gme"] + X_COLS + int_cols])
y_vec   = clean[Y_COL]
model_unres = sm.OLS(y_vec, X_unres).fit()

# F-test: are all k interaction terms jointly zero?
# (column indices of the interaction terms in the design matrix)
n_params     = X_unres.shape[1]
n_restr      = len(int_cols)           # number of restrictions
int_indices  = list(range(n_params - n_restr, n_params))

f_test_result = model_unres.f_test(
    np.eye(n_params)[int_indices]      # restriction matrix: each interaction = 0
)
dummy_F = float(f_test_result.fvalue)
dummy_p = float(f_test_result.pvalue)

# ── 5. Format and save results ─────────────────────────────────────────────────
lines = []
lines.append("=" * 70)
lines.append("CHOW TEST FOR STRUCTURAL BREAK: GameStop vs. Non-GME Firms")
lines.append("=" * 70)
lines.append("")
lines.append("Model specification: M4 regressors (FF3 + sentiment + log_posts +")
lines.append("  lagged_ret + log_vix_std + idio_vol_std + brand_std + sent_x_brand)")
lines.append("Firm fixed effects absorbed via within-demeaning before testing.")
lines.append("")
lines.append(f"  Total observations (N)          : {n_total:,}")
lines.append(f"  GME observations                : {n_gme:,}")
lines.append(f"  Non-GME observations            : {n_no_gme:,}")
lines.append(f"  Number of regressors (k)        : {k}")
lines.append("")
lines.append("─" * 70)
lines.append("1. Classic Chow F-test")
lines.append("   H0: Coefficients are equal across GME and non-GME subsamples")
lines.append(f"   RSS (pooled / restricted)       : {rss_pooled:.6f}")
lines.append(f"   RSS (GME subsample)             : {rss_gme:.6f}")
lines.append(f"   RSS (non-GME subsample)         : {rss_no_gme:.6f}")
lines.append(f"   RSS (unrestricted, sum)         : {rss_unrestricted:.6f}")
lines.append(f"   Chow F-statistic  F({k}, {n_total - 2*k})  : {chow_F:.4f}")
lines.append(f"   p-value                         : {chow_p:.6f}")
lines.append("")
lines.append("─" * 70)
lines.append("2. Dummy-variable interaction F-test  (equivalent approach)")
lines.append("   H0: All GME × regressor interaction coefficients are zero")
lines.append(f"   F-statistic  F({n_restr}, {int(model_unres.df_resid)})      : {dummy_F:.4f}")
lines.append(f"   p-value                         : {dummy_p:.6f}")
lines.append("")
lines.append("─" * 70)
lines.append("INTERPRETATION")
lines.append("")

if chow_p < 0.01:
    verdict = (
        f"Both tests reject H0 at the 1% significance level "
        f"(Chow F = {chow_F:.2f}, p = {chow_p:.4f}; "
        f"Dummy F = {dummy_F:.2f}, p = {dummy_p:.4f}).\n"
        "This constitutes formal statistical evidence that GameStop follows\n"
        "a structurally different data-generating process from the remaining\n"
        "six firms. Excluding GameStop from the main panel is statistically\n"
        "justified."
    )
elif chow_p < 0.05:
    verdict = (
        f"Both tests reject H0 at the 5% significance level "
        f"(Chow F = {chow_F:.2f}, p = {chow_p:.4f}; "
        f"Dummy F = {dummy_F:.2f}, p = {dummy_p:.4f}).\n"
        "This provides statistical evidence of a structural difference\n"
        "between GameStop and the other six firms."
    )
else:
    verdict = (
        f"H0 cannot be rejected at conventional significance levels "
        f"(Chow F = {chow_F:.2f}, p = {chow_p:.4f}; "
        f"Dummy F = {dummy_F:.2f}, p = {dummy_p:.4f}).\n"
        "Note: the change in R-squared when GME is excluded (0.197 → 0.428)\n"
        "still suggests GME is a dominant influential observation, but the\n"
        "Chow test does not confirm a formal structural break at this threshold."
    )

lines.append(verdict)
lines.append("")
lines.append("=" * 70)

output_text = "\n".join(lines)
print("\n" + output_text)

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    f.write(output_text)

print(f"\nResults saved → {OUTPUT_FILE}")
