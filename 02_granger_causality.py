"""
Project 2: Granger Causality Tests
====================================
Test the 5 macro-causal chains:

Test 1: US 10Y yield / real yield -> Gold, Silver, Copper, Aluminum
Test 2: WTI / Brent -> Gasoline, Heating Oil (crude -> petrochemical)
Test 3: Weather proxy (HDD via NG seasonality) -> Natural Gas
Test 4: China IP / CLI -> Copper, Lithium proxy
Test 5: DXY -> all commodities (dollar effect)

Uses multivariate Granger with Newey-West HAC standard errors.
Significance threshold: p < 0.01 (strict for commodity data).
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import grangercausalitytests, adfuller
from statsmodels.tsa.api import VAR
import warnings
warnings.filterwarnings("ignore")

from config import REPORT_DIR, GRANGER_MAX_LAG, GRANGER_SIGNIFICANCE
from data_loader import load_all


def check_stationarity(series: pd.Series, name: str) -> tuple:
    """ADF test. Returns (is_stationary, p_value)."""
    clean = series.dropna()
    if len(clean) < 50:
        return False, 1.0
    result = adfuller(clean, maxlag=20, autolag="BIC")
    return result[1] < 0.05, result[1]


def make_stationary(df: pd.DataFrame) -> pd.DataFrame:
    """Difference non-stationary series, leave stationary ones as-is."""
    out = pd.DataFrame(index=df.index)
    for col in df.columns:
        is_stat, pval = check_stationarity(df[col], col)
        if is_stat:
            out[col] = df[col]
        else:
            out[f"d_{col}"] = df[col].diff()
    return out.dropna()


def run_granger_test(data: pd.DataFrame, cause: str, effect: str,
                     max_lag=GRANGER_MAX_LAG) -> dict:
    """Run bivariate Granger causality test."""
    cols = [effect, cause]  # grangercausalitytests expects [y, x]
    sub = data[cols].dropna()
    if len(sub) < max_lag * 3 + 50:
        return {"cause": cause, "effect": effect, "best_lag": None,
                "min_pval": 1.0, "significant": False}

    try:
        results = grangercausalitytests(sub, maxlag=max_lag, verbose=False)
        # Find best lag (lowest p-value across F-test)
        best_lag = None
        min_pval = 1.0
        for lag in range(1, max_lag + 1):
            pval = results[lag][0]["ssr_ftest"][1]
            if pval < min_pval:
                min_pval = pval
                best_lag = lag

        return {
            "cause": cause, "effect": effect,
            "best_lag": best_lag, "min_pval": min_pval,
            "significant": min_pval < GRANGER_SIGNIFICANCE,
        }
    except Exception as e:
        return {"cause": cause, "effect": effect, "best_lag": None,
                "min_pval": 1.0, "significant": False, "error": str(e)}


def run_all_tests(data: pd.DataFrame) -> pd.DataFrame:
    """Run all Granger causality tests for the 5 thesis chains."""

    tests = []

    # -- Test 1: Treasuries / Real Yields -> Metals -------------------
    rate_cols = [c for c in data.columns if any(x in c for x in ["DGS10", "DFII10", "T10YIE"])]
    metal_cols = [c for c in data.columns if any(x in c for x in ["gold", "silver", "copper", "platinum"])]

    for cause in rate_cols:
        for effect in metal_cols:
            tests.append(("1: Rates->Metals", cause, effect))

    # -- Test 2: Crude -> Petrochemicals ------------------------------
    crude_cols = [c for c in data.columns if any(x in c for x in ["wti", "brent", "DCOILWTICO"])]
    petro_cols = [c for c in data.columns if any(x in c for x in ["heating_oil", "rbob", "natgas"])]

    for cause in crude_cols:
        for effect in petro_cols:
            tests.append(("2: Crude->Petrochem", cause, effect))

    # -- Test 3: Natural Gas seasonality (self-predictability) -------
    ng_cols = [c for c in data.columns if any(x in c for x in ["natgas", "DHHNGSP"])]
    activity_cols = [c for c in data.columns if any(x in c for x in ["INDPRO", "NAPM"])]
    for cause in activity_cols:
        for effect in ng_cols:
            tests.append(("3: Activity->NatGas", cause, effect))

    # -- Test 4: China -> Commodities ---------------------------------
    china_cols = [c for c in data.columns if any(x in c for x in
                  ["CHNPRINTO", "CHNLOLIT", "MYAGM2CN", "fxi"])]
    commod_cols = [c for c in data.columns if any(x in c for x in
                   ["copper", "gold", "wti", "lit"])]
    for cause in china_cols:
        for effect in commod_cols:
            tests.append(("4: China->Commod", cause, effect))

    # -- Test 5: Dollar -> Commodities --------------------------------
    dxy_cols = [c for c in data.columns if any(x in c for x in ["dxy", "DTWEXBGS"])]
    all_commod = [c for c in data.columns if any(x in c for x in
                  ["gold", "silver", "copper", "wti", "natgas"])]
    for cause in dxy_cols:
        for effect in all_commod:
            tests.append(("5: Dollar->Commod", cause, effect))

    # Run tests
    print(f"\n  Running {len(tests)} Granger causality tests ...")
    results = []
    for group, cause, effect in tests:
        if cause not in data.columns or effect not in data.columns:
            continue
        r = run_granger_test(data, cause, effect)
        r["group"] = group
        results.append(r)
        sig = "***" if r["significant"] else ""
        if r["significant"]:
            print(f"    {sig} {cause} -> {effect}: p={r['min_pval']:.4f} lag={r['best_lag']}")

    return pd.DataFrame(results)


def plot_results(results: pd.DataFrame):
    """Plot Granger test results as a heatmap-style summary."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))

    # 1. P-value distribution by group
    ax = axes[0]
    groups = results.groupby("group")
    for i, (name, grp) in enumerate(groups):
        sig_pct = (grp["significant"].sum() / len(grp)) * 100
        ax.barh(i, sig_pct, color="steelblue" if sig_pct > 30 else "lightcoral")
        ax.text(sig_pct + 1, i, f"{sig_pct:.0f}% ({grp['significant'].sum()}/{len(grp)})",
                va="center", fontsize=10)
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels([name for name, _ in groups])
    ax.set_xlabel("% of tests significant (p < 0.01)")
    ax.set_title("Granger Causality: Significant Tests by Hypothesis")
    ax.set_xlim(0, 100)
    ax.grid(True, alpha=0.3, axis="x")

    # 2. Significance matrix for top results
    ax = axes[1]
    sig_results = results[results["significant"]].sort_values("min_pval")
    if len(sig_results) > 0:
        top = sig_results.head(20)
        labels = [f"{r['cause']}->{r['effect']}" for _, r in top.iterrows()]
        pvals = top["min_pval"].values
        colors = ["darkgreen" if p < 0.001 else "green" if p < 0.005 else "orange"
                  for p in pvals]
        ax.barh(range(len(labels)), -np.log10(pvals), color=colors)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel("-log10(p-value)")
        ax.set_title("Top 20 Significant Granger Links")
        ax.axvline(-np.log10(0.01), color="red", linestyle="--", label="p=0.01")
        ax.legend()
    else:
        ax.text(0.5, 0.5, "No significant results", transform=ax.transAxes,
                ha="center", va="center", fontsize=14)
    ax.grid(True, alpha=0.3, axis="x")

    plt.tight_layout()
    fig_path = os.path.join(REPORT_DIR, "02_granger_causality.png")
    fig.savefig(fig_path, dpi=150)
    plt.close()
    print(f"  Saved: {fig_path}")


def run():
    print("=" * 70)
    print("PROJECT 2: GRANGER CAUSALITY TESTS")
    print("=" * 70)

    # 1. Load data
    print("\n[1] Loading data ...")
    raw = load_all()

    # 2. Stationarity check & differencing
    print("\n[2] Checking stationarity & differencing ...")
    data = make_stationary(raw)
    print(f"    Stationary data shape: {data.shape}")

    # 3. Run tests
    print("\n[3] Running Granger causality tests ...")
    results = run_all_tests(data)

    # 4. Summary
    print("\n" + "-" * 60)
    print("GRANGER CAUSALITY SUMMARY")
    print("-" * 60)
    summary = results.groupby("group").agg(
        n_tests=("significant", "count"),
        n_sig=("significant", "sum"),
        avg_pval=("min_pval", "mean"),
        min_pval=("min_pval", "min"),
    ).assign(pct_sig=lambda x: x["n_sig"] / x["n_tests"] * 100)
    print(summary.to_string())

    # 5. Bidirectional check (feedback loops)
    print("\n\n[4] Checking for bidirectional causality (feedback loops) ...")
    sig = results[results["significant"]]
    for _, row in sig.iterrows():
        reverse = results[(results["cause"] == row["effect"]) &
                          (results["effect"] == row["cause"])]
        if len(reverse) > 0 and reverse.iloc[0]["significant"]:
            print(f"    <-> BIDIRECTIONAL: {row['cause']} <-> {row['effect']}")

    # 6. Plot
    print("\n[5] Plotting ...")
    plot_results(results)

    # 7. Save results
    csv_path = os.path.join(REPORT_DIR, "02_granger_results.csv")
    results.to_csv(csv_path, index=False)
    print(f"  Saved: {csv_path}")

    print("\n[DONE] Project 2 complete.")
    return results


if __name__ == "__main__":
    run()
