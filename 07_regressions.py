"""
07_regressions.py
Estimate the three nested specifications:

    Model 1 (baseline FF3):
        excess_ret_it = alpha + b1*MKT_RF + b2*SMB + b3*HML + e

    Model 2 (sentiment-augmented):
        + b4*sent_it + b5*sent_lag1_it + b6*post_count_it

    Model 3 (sentiment × brand interaction):
        + b7*(sent_it * brand_it) + b8*brand_it

We estimate per-firm time-series regressions AND a pooled panel with
firm fixed effects and clustered standard errors.

Run:
    python 03_code/07_regressions.py
"""

import pandas as pd
import numpy as np
import statsmodels.api as sm
from linearmodels.panel import PanelOLS

from utils import PROCESSED_DATA, RESULTS


def per_firm_ts_regression(panel: pd.DataFrame, ticker: str, model: int) -> dict:
    """Run time-series regression for one firm; return coefs + stats."""
    df = panel[panel["ticker"] == ticker].dropna(subset=["excess_ret", "mkt_rf"]).copy()
    df["sent_lag1"] = df["sent_vader_mean"].shift(1)
    df["sent_x_brand"] = df["sent_vader_mean"] * df["brand_value_usd_bn"]
    df = df.dropna()

    y = df["excess_ret"]
    X_base = df[["mkt_rf", "smb", "hml"]]
    X_sent = df[["mkt_rf", "smb", "hml", "sent_vader_mean", "sent_lag1", "post_count"]]
    X_int  = df[["mkt_rf", "smb", "hml", "sent_vader_mean", "sent_lag1",
                 "post_count", "brand_value_usd_bn", "sent_x_brand"]]

    X = {1: X_base, 2: X_sent, 3: X_int}[model]
    X = sm.add_constant(X)
    res = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    return {
        "ticker": ticker,
        "model": model,
        "n_obs": int(res.nobs),
        "r2": res.rsquared,
        "r2_adj": res.rsquared_adj,
        "coefs": res.params.to_dict(),
        "tstats": res.tvalues.to_dict(),
        "pvalues": res.pvalues.to_dict(),
    }


def pooled_panel_regression(panel: pd.DataFrame, model: int):
    """Pooled panel regression with firm fixed effects, clustered SE."""
    df = panel.copy()
    df["sent_lag1"] = df.groupby("ticker")["sent_vader_mean"].shift(1)
    df["sent_x_brand"] = df["sent_vader_mean"] * df["brand_value_usd_bn"]
    df = df.dropna(subset=["excess_ret", "mkt_rf", "smb", "hml"])
    df = df.set_index(["ticker", "date"])

    spec_vars = {
        1: ["mkt_rf", "smb", "hml"],
        2: ["mkt_rf", "smb", "hml", "sent_vader_mean", "sent_lag1", "post_count"],
        3: ["mkt_rf", "smb", "hml", "sent_vader_mean", "sent_lag1", "post_count",
            "brand_value_usd_bn", "sent_x_brand"],
    }[model]

    # Drop NA on chosen regressors
    sub = df.dropna(subset=spec_vars + ["excess_ret"])
    y = sub["excess_ret"]
    X = sm.add_constant(sub[spec_vars])
    res = PanelOLS(y, X, entity_effects=True).fit(cov_type="clustered", cluster_entity=True)
    return res


def main():
    panel = pd.read_csv(PROCESSED_DATA / "panel.csv", parse_dates=["date"])

    # ---- Per-firm regressions ----
    rows = []
    for t in panel["ticker"].unique():
        for m in (1, 2, 3):
            try:
                rows.append(per_firm_ts_regression(panel, t, m))
            except Exception as e:
                print(f"  ! {t} model {m} failed: {e}")
    per_firm = pd.DataFrame(rows)
    per_firm.to_csv(RESULTS / "tables" / "per_firm_regressions.csv", index=False)

    # Pivot R2 comparison
    r2_pivot = per_firm.pivot(index="ticker", columns="model", values="r2_adj")
    r2_pivot.columns = [f"adj_R2_M{m}" for m in r2_pivot.columns]
    r2_pivot["delta_M2_M1"] = r2_pivot["adj_R2_M2"] - r2_pivot["adj_R2_M1"]
    r2_pivot["delta_M3_M1"] = r2_pivot["adj_R2_M3"] - r2_pivot["adj_R2_M1"]
    r2_pivot.to_csv(RESULTS / "tables" / "r2_comparison.csv")
    print("\nAdjusted R^2 across models:")
    print(r2_pivot.round(4))

    # ---- Pooled panel regressions ----
    print("\n=== Pooled panel regressions (firm FE, clustered SE) ===")
    for m in (1, 2, 3):
        print(f"\n--- Model {m} ---")
        res = pooled_panel_regression(panel, m)
        print(res.summary)
        with open(RESULTS / "tables" / f"pooled_panel_M{m}.txt", "w") as f:
            f.write(str(res))


if __name__ == "__main__":
    main()
