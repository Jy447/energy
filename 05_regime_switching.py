"""
Project 5: Markov Regime-Switching Model
==========================================
Test whether macro-commodity relationships change across regimes.

Key question: Is the Treasury-Gold-Metals relationship regime-dependent?
  - In "risk-off" regime: strong negative beta (flight to gold)
  - In "risk-on" regime: weak or reversed relationship

Models:
  1. MS-Regression: Gold returns = f(real yield change) with regime-dependent betas
  2. MS-Regression: Copper returns = f(DXY change, VIX change) with regime-dependent betas
  3. HMM on commodity returns for regime classification
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
from statsmodels.tsa.regime_switching.markov_autoregression import MarkovAutoregression
from hmmlearn.hmm import GaussianHMM
import warnings
warnings.filterwarnings("ignore")

from config import REPORT_DIR, REGIME_N_STATES, OOS_SPLIT
from data_loader import load_all


def fit_ms_regression(y: pd.Series, X: pd.DataFrame, k_regimes=2,
                      name="MS-Regression") -> dict:
    """Fit Markov-Switching Regression."""
    combined = pd.concat([y.rename("y"), X], axis=1).dropna()
    if len(combined) < 500:
        print(f"  SKIP {name}: insufficient data ({len(combined)})")
        return None

    print(f"\n  [{name}] Fitting {k_regimes}-regime model on {len(combined)} obs ...")

    try:
        model = MarkovRegression(
            combined["y"],
            k_regimes=k_regimes,
            exog=combined[X.columns],
            switching_variance=True,
        )
        result = model.fit(maxiter=200, disp=False)

        print(f"    Log-likelihood: {result.llf:.1f}")
        print(f"    AIC: {result.aic:.1f}")

        # Extract regime-dependent parameters
        params = {}
        for regime in range(k_regimes):
            regime_params = {}
            # Coefficients
            for i, col in enumerate(X.columns):
                try:
                    param_name = f"x{i+1}"
                    regime_params[col] = result.params.get(
                        f"beta.{col}[{regime}]",
                        result.params.iloc[regime * (len(X.columns) + 2) + i + 1]
                        if len(result.params) > regime * (len(X.columns) + 2) + i + 1
                        else np.nan
                    )
                except Exception:
                    regime_params[col] = np.nan
            params[f"regime_{regime}"] = regime_params

        # Smoothed probabilities
        smoothed_probs = result.smoothed_marginal_probabilities

        return {
            "name": name,
            "result": result,
            "params": params,
            "smoothed_probs": smoothed_probs,
            "n_obs": len(combined),
            "aic": result.aic,
        }
    except Exception as e:
        print(f"    FAILED: {e}")
        return None


def fit_hmm(returns: pd.DataFrame, n_states=2, name="HMM") -> dict:
    """Fit Gaussian HMM for regime classification."""
    data = returns.dropna()
    if len(data) < 500:
        print(f"  SKIP {name}: insufficient data")
        return None

    print(f"\n  [{name}] Fitting {n_states}-state HMM on {len(data)} obs, "
          f"{data.shape[1]} features ...")

    X = data.values

    best_model = None
    best_score = -np.inf
    for _ in range(5):  # multiple restarts
        try:
            model = GaussianHMM(
                n_components=n_states,
                covariance_type="full",
                n_iter=200,
                random_state=np.random.randint(10000),
            )
            model.fit(X)
            score = model.score(X)
            if score > best_score:
                best_score = score
                best_model = model
        except Exception:
            continue

    if best_model is None:
        print(f"    FAILED to fit HMM")
        return None

    states = best_model.predict(X)
    probs = best_model.predict_proba(X)

    # Label regimes by volatility (higher vol = risk-off)
    state_vols = []
    for s in range(n_states):
        mask = states == s
        if mask.sum() > 0:
            state_vols.append(X[mask].std())
        else:
            state_vols.append(0)

    print(f"    Log-likelihood: {best_score:.1f}")
    for s in range(n_states):
        pct = (states == s).mean() * 100
        vol = np.mean(state_vols[s]) if hasattr(state_vols[s], '__len__') else state_vols[s]
        label = "HIGH-VOL" if vol == max([np.mean(v) if hasattr(v, '__len__') else v for v in state_vols]) else "LOW-VOL"
        print(f"    State {s} ({label}): {pct:.1f}% of time, avg vol={vol:.4f}")

    return {
        "name": name,
        "model": best_model,
        "states": pd.Series(states, index=data.index),
        "probs": pd.DataFrame(probs, index=data.index,
                               columns=[f"state_{i}" for i in range(n_states)]),
        "state_vols": state_vols,
        "n_obs": len(data),
    }


def analyze_regime_dependent_returns(returns: pd.DataFrame, states: pd.Series,
                                     name="Regime Analysis"):
    """Analyze how returns differ across regimes."""
    print(f"\n  [{name}] Regime-dependent return statistics:")
    print(f"  {'':20s} {'Regime 0':>15s} {'Regime 1':>15s}")
    print(f"  {'-'*50}")

    for col in returns.columns:
        r = returns[col].reindex(states.index)
        for s in sorted(states.unique()):
            mask = states == s
            sr = r[mask]
            ann_ret = sr.mean() * 252
            ann_vol = sr.std() * np.sqrt(252)
            sharpe = ann_ret / ann_vol if ann_vol > 0 else 0

        r0 = r[states == 0]
        r1 = r[states == 1]
        print(f"  {col:20s} "
              f"ret={r0.mean()*252:+.1%} vol={r0.std()*np.sqrt(252):.1%} | "
              f"ret={r1.mean()*252:+.1%} vol={r1.std()*np.sqrt(252):.1%}")


def run():
    print("=" * 70)
    print("PROJECT 5: MARKOV REGIME-SWITCHING ANALYSIS")
    print("=" * 70)

    # 1. Load data
    print("\n[1] Loading data ...")
    raw = load_all()
    log_ret = np.log(raw / raw.shift(1))

    # Prepare variables
    price_cols = [c for c in ["gold", "silver", "copper", "wti", "natgas", "dxy", "spy"]
                  if c in log_ret.columns]
    rets = log_ret[price_cols].dropna() * 100  # percentage

    fred_diffs = pd.DataFrame()
    for c in ["DGS10", "DFII10", "T10YIE", "VIXCLS", "DTWEXBGS"]:
        if c in raw.columns:
            fred_diffs[c] = raw[c].diff()

    # -- Model 1: Gold = f(Real Yield) with regime-switching betas --
    print("\n[2] MS-Regression: Gold = f(Real Yield, VIX)")
    if "gold" in rets.columns and "DFII10" in fred_diffs.columns:
        gold_y = rets["gold"]
        gold_X = fred_diffs[["DFII10"]].copy()
        if "VIXCLS" in fred_diffs.columns:
            gold_X["VIXCLS"] = fred_diffs["VIXCLS"]
        gold_X = gold_X.reindex(gold_y.index)

        r1 = fit_ms_regression(gold_y, gold_X, name="Gold~RealYield+VIX")
        if r1:
            print(f"    Regime parameters: {r1['params']}")

    # -- Model 2: Copper = f(DXY, VIX) with regime-switching betas --
    print("\n[3] MS-Regression: Copper = f(DXY, VIX)")
    if "copper" in rets.columns:
        cu_y = rets["copper"]
        cu_X = pd.DataFrame()
        if "dxy" in rets.columns:
            cu_X["dxy"] = rets["dxy"]
        if "VIXCLS" in fred_diffs.columns:
            cu_X["VIXCLS"] = fred_diffs["VIXCLS"].reindex(cu_y.index)
        if len(cu_X.columns) > 0:
            r2 = fit_ms_regression(cu_y, cu_X, name="Copper~DXY+VIX")

    # -- Model 3: HMM on multi-commodity returns --------------------
    print("\n[4] HMM Regime Classification (multi-commodity)")
    hmm_cols = [c for c in ["gold", "copper", "wti", "spy"] if c in rets.columns]
    r3 = fit_hmm(rets[hmm_cols], n_states=2, name="Commodity HMM")

    if r3:
        analyze_regime_dependent_returns(rets, r3["states"], "Commodity Regimes")

    # -- Model 4: MS-AR on WTI for volatility regimes ---------------
    print("\n[5] MS-AR: WTI Volatility Regimes")
    if "wti" in rets.columns:
        wti = rets["wti"].dropna()
        if len(wti) > 500:
            try:
                ms_ar = MarkovAutoregression(
                    wti, k_regimes=2, order=2, switching_variance=True
                )
                ms_ar_fit = ms_ar.fit(maxiter=200, disp=False)
                print(f"    AIC: {ms_ar_fit.aic:.1f}")

                for regime in range(2):
                    sigma = ms_ar_fit.params.get(f"sigma2[{regime}]", np.nan)
                    print(f"    Regime {regime}: sigma2={sigma:.4f}")

            except Exception as e:
                print(f"    MS-AR failed: {e}")

    # -- Plots -------------------------------------------------------
    print("\n[6] Plotting ...")
    fig, axes = plt.subplots(3, 1, figsize=(16, 14))

    # Plot 1: HMM regime probabilities over time
    ax = axes[0]
    if r3:
        probs = r3["probs"]
        ax.fill_between(probs.index, 0, probs.iloc[:, 0], alpha=0.5,
                         label="Regime 0 (low-vol)", color="green")
        ax.fill_between(probs.index, 0, probs.iloc[:, 1], alpha=0.5,
                         label="Regime 1 (high-vol)", color="red")
        ax.set_title("HMM Regime Probabilities (Commodity Complex)")
        ax.legend()
        ax.set_ylabel("Probability")
    ax.grid(True, alpha=0.3)

    # Plot 2: Commodity returns colored by regime
    ax = axes[1]
    if r3 and "gold" in rets.columns:
        gold_cum = rets["gold"].reindex(r3["states"].index).cumsum() / 100
        states = r3["states"]
        for s in sorted(states.unique()):
            mask = states == s
            color = "green" if s == 0 else "red"
            ax.fill_between(gold_cum.index, gold_cum.min(), gold_cum.max(),
                            where=mask, alpha=0.1, color=color)
        gold_cum.plot(ax=ax, color="goldenrod", linewidth=1.5, label="Gold cumulative")
        if "copper" in rets.columns:
            cu_cum = rets["copper"].reindex(r3["states"].index).cumsum() / 100
            cu_cum.plot(ax=ax, color="brown", linewidth=1.5, label="Copper cumulative")
        ax.set_title("Cumulative Returns with Regime Overlay")
        ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 3: Regime-conditional correlations
    ax = axes[2]
    if r3:
        states = r3["states"]
        corr_data = rets[hmm_cols].reindex(states.index)
        regime_corrs = []
        for s in sorted(states.unique()):
            mask = states == s
            corr = corr_data[mask].corr()
            regime_corrs.append(corr)

        # Plot as grouped bars
        pairs = []
        corr0_vals = []
        corr1_vals = []
        cols = corr_data.columns.tolist()
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                pairs.append(f"{cols[i]}-{cols[j]}")
                corr0_vals.append(regime_corrs[0].iloc[i, j])
                if len(regime_corrs) > 1:
                    corr1_vals.append(regime_corrs[1].iloc[i, j])

        x = np.arange(len(pairs))
        width = 0.35
        ax.bar(x - width/2, corr0_vals, width, label="Regime 0 (calm)", color="green", alpha=0.7)
        if corr1_vals:
            ax.bar(x + width/2, corr1_vals, width, label="Regime 1 (stress)", color="red", alpha=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels(pairs, rotation=45, ha="right", fontsize=8)
        ax.set_ylabel("Correlation")
        ax.set_title("Regime-Conditional Pairwise Correlations")
        ax.legend()
        ax.axhline(0, color="black", linewidth=0.5)
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    fig_path = os.path.join(REPORT_DIR, "05_regime_switching.png")
    fig.savefig(fig_path, dpi=150)
    plt.close()
    print(f"  Saved: {fig_path}")

    print("\n[DONE] Project 5 complete.")
    return r3


if __name__ == "__main__":
    run()
