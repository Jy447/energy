"""
Project 4: VAR / Impulse Response Analysis
============================================
Model supply-shock transmission through the energy chain:
  Crude Oil -> Gasoline -> Heating Oil -> Natural Gas

Also: Macro shocks ->  Commodity complex
  DXY / Rates / VIX -> Gold / Copper / Oil

Uses:
  - VAR with BIC lag selection
  - Orthogonalized Impulse Response Functions (IRFs)
  - Forecast Error Variance Decomposition (FEVD)
  - Bootstrap confidence intervals
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller
import warnings
warnings.filterwarnings("ignore")

from config import REPORT_DIR, VAR_MAX_LAGS, OOS_SPLIT
from data_loader import load_all


def make_stationary_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Convert levels to log-returns for stationarity."""
    out = np.log(df / df.shift(1)).dropna()
    # Scale up for numerical stability in VAR
    return out * 100


def select_var_order(data: pd.DataFrame, max_lag=VAR_MAX_LAGS) -> int:
    """Select VAR lag order via BIC."""
    model = VAR(data.dropna())
    try:
        result = model.select_order(maxlags=max_lag)
        lag = result.bic
        print(f"    BIC-optimal lag: {lag}")
        return max(1, lag)
    except Exception:
        return 5


def run_var_analysis(data: pd.DataFrame, variables: list, name: str,
                     n_periods=20, boot_ci=True) -> dict:
    """Fit VAR, compute IRFs and FEVD."""
    sub = data[variables].dropna()
    if len(sub) < 200:
        print(f"  SKIP {name}: insufficient data ({len(sub)} obs)")
        return None

    print(f"\n  [{name}] {len(sub)} obs, {len(variables)} variables")

    # Select lag
    lag = select_var_order(sub)

    # Fit VAR
    model = VAR(sub)
    fitted = model.fit(lag)

    print(f"    AIC={fitted.aic:.1f}  BIC={fitted.bic:.1f}")

    # IRF
    irf = fitted.irf(n_periods)

    # FEVD
    fevd = fitted.fevd(n_periods)

    return {
        "name": name,
        "fitted": fitted,
        "irf": irf,
        "fevd": fevd,
        "variables": variables,
        "n_obs": len(sub),
        "lag": lag,
    }


def plot_irf(result: dict, fig_path: str):
    """Plot IRF for a VAR result."""
    irf = result["irf"]
    variables = result["variables"]
    n_vars = len(variables)

    fig, axes = plt.subplots(n_vars, n_vars, figsize=(4 * n_vars, 3 * n_vars))
    if n_vars == 1:
        axes = np.array([[axes]])

    for i in range(n_vars):
        for j in range(n_vars):
            ax = axes[i, j]
            response = irf.irfs[:, i, j]
            ax.plot(response, linewidth=1.5, color="steelblue")
            # Confidence bands via stderr
            try:
                stderr = irf.stderr()
                if stderr is not None:
                    upper = response + 1.96 * stderr[:, i, j]
                    lower = response - 1.96 * stderr[:, i, j]
                    ax.fill_between(range(len(response)), lower, upper,
                                    alpha=0.15, color="steelblue")
            except Exception:
                pass
            ax.axhline(0, color="black", linewidth=0.5)
            ax.set_title(f"{variables[j]} -> {variables[i]}", fontsize=9)
            ax.grid(True, alpha=0.2)
            if i == n_vars - 1:
                ax.set_xlabel("Days")

    fig.suptitle(f"Impulse Response Functions: {result['name']}\n"
                 f"(lag={result['lag']}, n={result['n_obs']})", fontsize=13)
    plt.tight_layout()
    fig.savefig(fig_path, dpi=150)
    plt.close()


def plot_fevd(result: dict, fig_path: str):
    """Plot FEVD as stacked area chart."""
    fevd = result["fevd"]
    variables = result["variables"]
    n_vars = len(variables)

    fig, axes = plt.subplots(1, n_vars, figsize=(5 * n_vars, 4))
    if n_vars == 1:
        axes = [axes]

    colors = plt.cm.Set2(np.linspace(0, 1, n_vars))

    for i in range(n_vars):
        ax = axes[i]
        decomp = fevd.decomp[:, i, :]  # (periods, n_vars)
        ax.stackplot(range(len(decomp)), decomp.T, labels=variables,
                     colors=colors, alpha=0.8)
        ax.set_title(f"FEVD: {variables[i]}", fontsize=10)
        ax.set_xlabel("Horizon (days)")
        ax.set_ylabel("Fraction of variance")
        ax.set_ylim(0, 1)
        if i == 0:
            ax.legend(loc="center left", fontsize=7)
        ax.grid(True, alpha=0.2)

    fig.suptitle(f"Forecast Error Variance Decomposition: {result['name']}", fontsize=13)
    plt.tight_layout()
    fig.savefig(fig_path, dpi=150)
    plt.close()


def run():
    print("=" * 70)
    print("PROJECT 4: VAR / IMPULSE RESPONSE ANALYSIS")
    print("=" * 70)

    # 1. Load data
    print("\n[1] Loading data ...")
    raw = load_all()

    # 2. Convert to stationary returns
    print("\n[2] Computing log-returns ...")
    price_cols = [c for c in raw.columns if c in
                  ["wti", "brent", "natgas", "rbob", "heating_oil",
                   "gold", "silver", "copper", "platinum",
                   "dxy", "spy", "eem", "fxi", "lit"]]
    fred_daily = [c for c in raw.columns if c in
                  ["VIXCLS", "DGS10", "DFII10", "T10YIE", "DTWEXBGS",
                   "BAMLH0A0HYM2"]]

    # Price series -> log returns
    rets = make_stationary_returns(raw[price_cols])
    # FRED daily: some already stationary (rates), difference the rest
    for c in fred_daily:
        if c in raw.columns:
            rets[c] = raw[c].diff()
    rets = rets.dropna()

    # -- VAR System 1: Energy Chain ----------------------------------
    print("\n[3] VAR System 1: Energy Supply Chain")
    energy_vars = [c for c in ["wti", "rbob", "heating_oil", "natgas"]
                   if c in rets.columns]
    r1 = run_var_analysis(rets, energy_vars, "Energy Chain")
    if r1:
        plot_irf(r1, os.path.join(REPORT_DIR, "04_irf_energy.png"))
        plot_fevd(r1, os.path.join(REPORT_DIR, "04_fevd_energy.png"))
        print(f"    Saved IRF and FEVD plots")

    # -- VAR System 2: Macro -> Metals -------------------------------
    print("\n[4] VAR System 2: Macro -> Metals")
    macro_vars = [c for c in ["DFII10", "VIXCLS", "dxy", "gold", "copper"]
                  if c in rets.columns]
    r2 = run_var_analysis(rets, macro_vars, "Macro->Metals")
    if r2:
        plot_irf(r2, os.path.join(REPORT_DIR, "04_irf_macro_metals.png"))
        plot_fevd(r2, os.path.join(REPORT_DIR, "04_fevd_macro_metals.png"))
        print(f"    Saved IRF and FEVD plots")

    # -- VAR System 3: Gold-Treasury-Dollar nexus -------------------
    print("\n[5] VAR System 3: Gold-Treasury-Dollar Nexus")
    nexus_vars = [c for c in ["DGS10", "dxy", "gold", "silver"]
                  if c in rets.columns]
    r3 = run_var_analysis(rets, nexus_vars, "Gold-Treasury-Dollar")
    if r3:
        plot_irf(r3, os.path.join(REPORT_DIR, "04_irf_gold_nexus.png"))
        plot_fevd(r3, os.path.join(REPORT_DIR, "04_fevd_gold_nexus.png"))
        print(f"    Saved IRF and FEVD plots")

    # -- VAR System 4: China -> Commodities --------------------------
    print("\n[6] VAR System 4: China -> Commodities")
    china_vars = [c for c in ["fxi", "copper", "wti", "gold"]
                  if c in rets.columns]
    r4 = run_var_analysis(rets, china_vars, "China->Commodities")
    if r4:
        plot_irf(r4, os.path.join(REPORT_DIR, "04_irf_china.png"))
        plot_fevd(r4, os.path.join(REPORT_DIR, "04_fevd_china.png"))
        print(f"    Saved IRF and FEVD plots")

    # -- Summary -----------------------------------------------------
    print("\n" + "-" * 60)
    print("VARIANCE DECOMPOSITION SUMMARY (at 20-day horizon)")
    print("-" * 60)

    for result in [r1, r2, r3, r4]:
        if result is None:
            continue
        fevd = result["fevd"]
        variables = result["variables"]
        print(f"\n  {result['name']}:")
        decomp = fevd.decomp[-1]  # last horizon
        for i, target in enumerate(variables):
            sources = {variables[j]: f"{decomp[i, j]:.1%}" for j in range(len(variables))}
            own_pct = decomp[i, i]
            external = 1 - own_pct
            print(f"    {target:15s}: {external:.0%} explained by others | {sources}")

    print("\n[DONE] Project 4 complete.")
    return r1, r2, r3, r4


if __name__ == "__main__":
    run()
