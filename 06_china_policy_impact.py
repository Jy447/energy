"""
Project 6: China Policy Impact Analysis
==========================================
Two sub-analyses:

A) Export Controls -> Metal Prices
   - Diff-in-Diff: controlled metals (silver, tin) vs control group (nickel, zinc)
   - Synthetic counterfactual via regression on pre-intervention data

B) Anti-Deflation Policy -> Commodity Prices
   - Factor model: does China credit impulse explain lithium/copper after
     controlling for carry, momentum, DXY, and global growth?
   - Rolling beta of commodities on China factors
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

from config import REPORT_DIR, CHINA_EXPORT_CONTROLS, OOS_SPLIT
from data_loader import load_all


# =======================================================================
# Part A: Export Controls -> Metals (Diff-in-Diff)
# =======================================================================

def diff_in_diff(treatment: pd.Series, control: pd.Series,
                 event_date: str, pre_window=120, post_window=60) -> dict:
    """
    Simple Diff-in-Diff analysis.
    Treatment: metal affected by export control
    Control: similar metal NOT affected
    """
    event = pd.Timestamp(event_date)

    # Normalize both to 100 at event date
    t = treatment / treatment.loc[:event].iloc[-1] * 100
    c = control / control.loc[:event].iloc[-1] * 100

    # Pre-period
    pre_start = event - pd.Timedelta(days=pre_window * 1.5)
    pre_t = t.loc[pre_start:event]
    pre_c = c.loc[pre_start:event]

    # Post-period
    post_end = event + pd.Timedelta(days=post_window * 1.5)
    post_t = t.loc[event:post_end]
    post_c = c.loc[event:post_end]

    if len(pre_t) < 20 or len(post_t) < 10:
        return {"did_estimate": np.nan, "t_stat": np.nan, "p_val": np.nan}

    # DiD = (post_treatment - pre_treatment) - (post_control - pre_control)
    pre_diff = (pre_t - pre_c).dropna().mean()
    post_diff = (post_t - post_c).dropna().mean()
    did = post_diff - pre_diff

    # Standard error via regression
    # Create panel: y = alpha + beta1*post + beta2*treated + beta3*(post*treated) + e
    t_rets = t.pct_change().dropna()
    c_rets = c.pct_change().dropna()

    combined_idx = t_rets.index.intersection(c_rets.index)
    n = len(combined_idx)
    if n < 30:
        return {"did_estimate": did, "t_stat": np.nan, "p_val": np.nan}

    y = pd.concat([t_rets.reindex(combined_idx), c_rets.reindex(combined_idx)])
    post_dummy = pd.Series(0, index=y.index)
    post_dummy[y.index >= event] = 1
    treated_dummy = pd.Series([1]*n + [0]*n, index=y.index)
    interaction = post_dummy * treated_dummy

    X = sm.add_constant(pd.DataFrame({
        "post": post_dummy, "treated": treated_dummy, "interaction": interaction
    }))
    try:
        reg = sm.OLS(y.values, X.values).fit(cov_type="HAC", cov_kwds={"maxlags": 10})
        did_coef = reg.params[3]  # interaction term
        t_stat = reg.tvalues[3]
        p_val = reg.pvalues[3]
    except Exception:
        did_coef, t_stat, p_val = did, np.nan, np.nan

    return {
        "did_estimate": did_coef,
        "t_stat": t_stat,
        "p_val": p_val,
        "pre_diff": pre_diff,
        "post_diff": post_diff,
        "treatment": t,
        "control": c,
        "event_date": event,
    }


def synthetic_counterfactual(target: pd.Series, controls: pd.DataFrame,
                             event_date: str, pre_window=252) -> dict:
    """
    Build synthetic counterfactual: predict target from controls in pre-period,
    then measure gap in post-period.
    """
    event = pd.Timestamp(event_date)
    pre_start = event - pd.Timedelta(days=pre_window * 1.5)

    # Pre-period regression
    pre_target = target.loc[pre_start:event].dropna()
    pre_controls = controls.loc[pre_start:event].reindex(pre_target.index).dropna()
    common = pre_target.index.intersection(pre_controls.index)

    if len(common) < 60:
        return None

    y_pre = pre_target.reindex(common)
    X_pre = sm.add_constant(pre_controls.reindex(common))
    reg = sm.OLS(y_pre, X_pre).fit()

    # Post-period prediction
    post_target = target.loc[event:]
    post_controls = controls.loc[event:].reindex(post_target.index).dropna()
    common_post = post_target.index.intersection(post_controls.index)

    X_post = sm.add_constant(post_controls.reindex(common_post))
    predicted = reg.predict(X_post)
    actual = post_target.reindex(common_post)

    gap = actual - predicted
    cum_gap = gap.cumsum()

    return {
        "actual": actual,
        "predicted": pd.Series(predicted, index=common_post),
        "gap": gap,
        "cum_gap": cum_gap,
        "r2_pre": reg.rsquared,
        "event_date": event,
    }


# =======================================================================
# Part B: China Factor Model
# =======================================================================

def china_factor_model(commodity_ret: pd.Series, factors: pd.DataFrame,
                       china_factor: pd.Series, name="") -> dict:
    """
    Test if China factor adds explanatory power beyond standard factors.
    Standard factors: momentum (own), DXY, VIX
    China factor: FXI returns, China CLI, or credit impulse
    """
    # Base model
    common = commodity_ret.dropna().index.intersection(factors.dropna().index)
    common = common.intersection(china_factor.dropna().index)

    if len(common) < 252:
        return None

    y = commodity_ret.reindex(common)
    X_base = sm.add_constant(factors.reindex(common))
    base_fit = sm.OLS(y, X_base).fit(cov_type="HAC", cov_kwds={"maxlags": 10})

    # Augmented model (+ China factor)
    X_aug = X_base.copy()
    X_aug["china"] = china_factor.reindex(common)
    aug_fit = sm.OLS(y, X_aug).fit(cov_type="HAC", cov_kwds={"maxlags": 10})

    # China factor significance
    china_tstat = aug_fit.tvalues["china"]
    china_pval = aug_fit.pvalues["china"]
    r2_improvement = aug_fit.rsquared - base_fit.rsquared

    print(f"    {name:25s}: China beta={aug_fit.params['china']:+.4f}  "
          f"t={china_tstat:+.2f}  p={china_pval:.3f}  "
          f"dR2={r2_improvement:+.4f}")

    return {
        "name": name,
        "china_beta": aug_fit.params["china"],
        "china_tstat": china_tstat,
        "china_pval": china_pval,
        "r2_base": base_fit.rsquared,
        "r2_augmented": aug_fit.rsquared,
        "r2_improvement": r2_improvement,
        "base_fit": base_fit,
        "aug_fit": aug_fit,
    }


def rolling_china_beta(commodity_ret: pd.Series, china_factor: pd.Series,
                       window=252) -> pd.Series:
    """Compute rolling beta of commodity on China factor."""
    common = commodity_ret.dropna().index.intersection(china_factor.dropna().index)
    y = commodity_ret.reindex(common)
    x = china_factor.reindex(common)

    betas = pd.Series(index=common, dtype=float)
    for i in range(window, len(common)):
        y_w = y.iloc[i-window:i]
        x_w = x.iloc[i-window:i]
        cov = np.cov(y_w, x_w)[0, 1]
        var = np.var(x_w)
        betas.iloc[i] = cov / var if var > 0 else 0

    return betas


def run():
    print("=" * 70)
    print("PROJECT 6: CHINA POLICY IMPACT ANALYSIS")
    print("=" * 70)

    # 1. Load data
    print("\n[1] Loading data ...")
    raw = load_all()
    log_ret = np.log(raw / raw.shift(1))

    # ===============================================================
    # PART A: Export Controls -> Metals
    # ===============================================================
    print("\n" + "=" * 50)
    print("PART A: CHINA EXPORT CONTROLS -> METAL PRICES")
    print("=" * 50)

    # Treatment: silver (controlled Jan 2026), gold (safe haven)
    # Control: copper (not controlled yet)
    treatments = {
        "silver": "silver",
        "gold": "gold",
    }
    controls_col = "copper"

    for event_date, event_desc in CHINA_EXPORT_CONTROLS.items():
        print(f"\n  Event: {event_date} — {event_desc}")
        for treat_name, treat_col in treatments.items():
            if treat_col in raw.columns and controls_col in raw.columns:
                r = diff_in_diff(raw[treat_col], raw[controls_col], event_date)
                if r["t_stat"] is not np.nan:
                    sig = "***" if r["p_val"] < 0.01 else "**" if r["p_val"] < 0.05 else ""
                    print(f"    {treat_name} vs {controls_col}: "
                          f"DiD={r['did_estimate']:+.4f}  t={r['t_stat']:+.2f}  "
                          f"p={r['p_val']:.3f}  {sig}")

    # Synthetic counterfactual for silver around Jan 2026 export control
    print("\n  Synthetic Counterfactual: Silver post-Jan 2026")
    if "silver" in raw.columns:
        control_cols = [c for c in ["copper", "gold", "platinum"]
                        if c in raw.columns and c != "silver"]
        if control_cols:
            sc = synthetic_counterfactual(
                raw["silver"], raw[control_cols],
                "2026-01-01", pre_window=504
            )
            if sc:
                print(f"    Pre-period R2: {sc['r2_pre']:.3f}")
                avg_gap = sc["gap"].mean()
                print(f"    Avg daily gap (actual-predicted): {avg_gap:+.2f}")
                cum = sc["cum_gap"].iloc[-1] if len(sc["cum_gap"]) > 0 else 0
                print(f"    Cumulative gap: {cum:+.1f}")

    # ===============================================================
    # PART B: China Factor Model
    # ===============================================================
    print("\n" + "=" * 50)
    print("PART B: CHINA ANTI-DEFLATION -> COMMODITY FACTOR MODEL")
    print("=" * 50)

    # Standard factors
    factors = pd.DataFrame()
    if "dxy" in log_ret.columns:
        factors["dxy"] = log_ret["dxy"]
    if "VIXCLS" in raw.columns:
        factors["vix_chg"] = raw["VIXCLS"].diff()
    if "spy" in log_ret.columns:
        factors["spy"] = log_ret["spy"]

    # China factor: FXI returns (China large-cap ETF)
    china_factor = log_ret.get("fxi")

    if china_factor is not None and len(factors.columns) > 0:
        print("\n  Testing China factor (FXI) significance:")
        targets = {
            "Copper": "copper",
            "Gold": "gold",
            "WTI": "wti",
            "Silver": "silver",
        }

        factor_results = {}
        for name, col in targets.items():
            if col in log_ret.columns:
                r = china_factor_model(log_ret[col], factors, china_factor, name)
                if r:
                    factor_results[name] = r

        # Rolling China beta
        print("\n  Rolling China Beta (252-day window):")
        rolling_betas = {}
        for name, col in targets.items():
            if col in log_ret.columns:
                beta = rolling_china_beta(log_ret[col], china_factor)
                rolling_betas[name] = beta
                recent = beta.dropna().tail(60).mean()
                historical = beta.dropna().mean()
                print(f"    {name:12s}: current(60d avg)={recent:+.3f}  "
                      f"historical={historical:+.3f}  "
                      f"ratio={recent/historical:.1f}x" if historical != 0 else "")

    # -- China CLI impact -------------------------------------------
    print("\n  Testing China CLI factor:")
    if "CHNLOLITONOSTSAM" in raw.columns:
        cli_chg = raw["CHNLOLITONOSTSAM"].pct_change()
        for name, col in targets.items():
            if col in log_ret.columns:
                china_factor_model(log_ret[col], factors, cli_chg, f"{name} (CLI)")

    # ===============================================================
    # Plots
    # ===============================================================
    print("\n[Plotting] ...")
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # Plot 1: Synthetic counterfactual for silver
    ax = axes[0, 0]
    if 'sc' in dir() and sc:
        sc["actual"].plot(ax=ax, label="Silver (actual)", color="silver", linewidth=1.5)
        sc["predicted"].plot(ax=ax, label="Silver (counterfactual)", color="blue",
                             linewidth=1.5, linestyle="--")
        ax.axvline(sc["event_date"], color="red", linestyle="--", label="Export control")
        ax.set_title("Silver: Actual vs Synthetic Counterfactual")
        ax.legend()
    else:
        ax.text(0.5, 0.5, "Insufficient data for counterfactual",
                transform=ax.transAxes, ha="center")
    ax.grid(True, alpha=0.3)

    # Plot 2: Rolling China betas
    ax = axes[0, 1]
    if rolling_betas:
        for name, beta in rolling_betas.items():
            beta.dropna().plot(ax=ax, label=name, linewidth=1)
        ax.axhline(0, color="black", linewidth=0.5)
        ax.set_title("Rolling 252d Beta on China (FXI)")
        ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 3: Factor model R2 comparison
    ax = axes[1, 0]
    if factor_results:
        names = list(factor_results.keys())
        r2_base = [factor_results[n]["r2_base"] for n in names]
        r2_aug = [factor_results[n]["r2_augmented"] for n in names]
        x = np.arange(len(names))
        width = 0.35
        ax.bar(x - width/2, r2_base, width, label="Base (DXY+VIX+SPY)", color="steelblue")
        ax.bar(x + width/2, r2_aug, width, label="+ China factor", color="orange")
        ax.set_xticks(x)
        ax.set_xticklabels(names)
        ax.set_ylabel("R2")
        ax.set_title("Factor Model: R2 with and without China Factor")
        ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    # Plot 4: China factor t-stats
    ax = axes[1, 1]
    if factor_results:
        names = list(factor_results.keys())
        tstats = [factor_results[n]["china_tstat"] for n in names]
        colors = ["green" if abs(t) > 3.0 else "orange" if abs(t) > 1.96 else "gray"
                  for t in tstats]
        ax.barh(names, tstats, color=colors)
        ax.axvline(1.96, color="red", linestyle="--", label="p=0.05")
        ax.axvline(-1.96, color="red", linestyle="--")
        ax.axvline(3.0, color="darkred", linestyle=":", label="HLZ threshold (t>3)")
        ax.axvline(-3.0, color="darkred", linestyle=":")
        ax.set_xlabel("t-statistic")
        ax.set_title("China Factor Significance\n(green=t>3, orange=t>1.96)")
        ax.legend()
    ax.grid(True, alpha=0.3, axis="x")

    plt.tight_layout()
    fig_path = os.path.join(REPORT_DIR, "06_china_policy.png")
    fig.savefig(fig_path, dpi=150)
    plt.close()
    print(f"  Saved: {fig_path}")

    print("\n[DONE] Project 6 complete.")


if __name__ == "__main__":
    run()
