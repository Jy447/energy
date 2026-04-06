"""
Oil Forward Curve & Spread Analysis — Main Pipeline

Fetches spot and futures prices for WTI, Brent, Gasoline, Heating Oil,
builds forward curves, and computes key spreads.

Usage:
    cd energy/oil_hedge_book
    python run_oil.py
"""
import sys
import os
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import REPORT_DIR, RISK_FREE_RATE
from forward_curve import (
    fetch_oil_prices,
    fetch_oil_price_detail,
    fetch_futures_curve,
    build_oil_forward_curve,
    curve_to_dataframe,
    compute_crack_spread,
    compute_wti_brent_spread,
)


def main():
    t0 = time.time()
    print("=" * 60)
    print("  OIL FORWARD CURVE & SPREAD ANALYSIS")
    print(f"  Run: {datetime.now():%Y-%m-%d %H:%M}")
    print("=" * 60)

    # ── Step 1: Fetch prices ─────────────────────────────────────
    print("\n[1] Fetching oil prices ...")
    prices = fetch_oil_prices()
    print(f"    Date range: {prices.index[0]:%Y-%m-%d} to {prices.index[-1]:%Y-%m-%d}")
    print(f"    Latest prices:")
    for col in prices.columns:
        last = prices[col].dropna().iloc[-1]
        print(f"      {col:18s}: ${last:.2f}")

    # ── Step 2: Fetch real WTI futures strip ────────────────────
    print("\n[2] Fetching real WTI futures strip ...")
    wti_spot = prices["WTI"].dropna().iloc[-1]
    wti_futures_obs = fetch_futures_curve("WTI")

    wti_curve = build_oil_forward_curve(
        "WTI", spot=wti_spot, futures_obs=wti_futures_obs)

    print(f"\n    Spot:       ${wti_curve.spot:.2f}/bbl")
    print(f"    3M fwd:     ${wti_curve.forward_prices[2]:.2f}/bbl")
    print(f"    6M fwd:     ${wti_curve.forward_prices[5]:.2f}/bbl")
    print(f"    12M fwd:    ${wti_curve.forward_prices[11]:.2f}/bbl")
    print(f"    24M fwd:    ${wti_curve.forward_prices[-1]:.2f}/bbl")
    print(f"    Structure:  {wti_curve.contango_backwardation}")
    print(f"    Carry:      {wti_curve.carry * 100:.2f}% annualized")
    print(f"    Conv yield: {wti_curve.implied_convenience_yield * 100:.2f}%")

    print("\n    Forward Curve Table:")
    wti_df = curve_to_dataframe(wti_curve)
    for _, row in wti_df.iterrows():
        m = int(row["tenor_months"])
        if m in [1, 2, 3, 6, 9, 12, 18, 24]:
            print(f"      M{m:2d}: ${row['forward_price']:.2f}  "
                  f"({row['premium_to_spot_pct']:+.2f}%)  "
                  f"roll: {row['roll_yield_monthly']:.3f}%")

    # ── Step 3: Fetch real Brent futures strip ───────────────────
    print("\n[3] Fetching real Brent futures strip ...")
    if "Brent" in prices.columns:
        brent_spot = prices["Brent"].dropna().iloc[-1]
        brent_futures_obs = fetch_futures_curve("Brent")

        brent_curve = build_oil_forward_curve(
            "Brent", spot=brent_spot, futures_obs=brent_futures_obs)

        print(f"\n    Spot:       ${brent_curve.spot:.2f}/bbl")
        print(f"    12M fwd:    ${brent_curve.forward_prices[11]:.2f}/bbl")
        print(f"    Structure:  {brent_curve.contango_backwardation}")
        print(f"    Carry:      {brent_curve.carry * 100:.2f}% annualized")
        print(f"    Conv yield: {brent_curve.implied_convenience_yield * 100:.2f}%")
    else:
        brent_curve = None
        print("    WARN: Brent data not available")

    # ── Step 5: WTI-Brent spread ─────────────────────────────────
    print("\n[5] WTI-Brent spread ...")
    if "Brent" in prices.columns:
        wb_spread = compute_wti_brent_spread(prices)
        latest = wb_spread.iloc[-1]
        print(f"    WTI:         ${latest['WTI']:.2f}")
        print(f"    Brent:       ${latest['Brent']:.2f}")
        print(f"    Spread:      ${latest['spread']:.2f}/bbl")
        print(f"    Spread %:    {latest['spread_pct']:.2f}%")
        print(f"    Z-score:     {latest['spread_zscore']:.2f}")

        # Historical stats
        hist = wb_spread["spread"]
        print(f"\n    Historical spread stats:")
        print(f"      Mean:    ${hist.mean():.2f}")
        print(f"      Std:     ${hist.std():.2f}")
        print(f"      Min:     ${hist.min():.2f}")
        print(f"      Max:     ${hist.max():.2f}")
    else:
        wb_spread = None

    # ── Step 6: 3:2:1 Crack spread ───────────────────────────────
    print("\n[6] 3:2:1 Crack spread ...")
    try:
        crack = compute_crack_spread(prices)
        print(f"    Crude:          ${crack.crude_price:.2f}/bbl")
        print(f"    Gasoline:       ${crack.gasoline_price:.4f}/gal "
              f"(${crack.gasoline_price * 42:.2f}/bbl)")
        print(f"    Heating Oil:    ${crack.heating_oil_price:.4f}/gal "
              f"(${crack.heating_oil_price * 42:.2f}/bbl)")
        print(f"    Crack spread:   ${crack.crack_spread:.2f}/bbl")
        print(f"    Crack margin:   {crack.crack_margin_pct:.1f}% of crude")

        # Historical stats
        ch = crack.history["crack_spread"]
        print(f"\n    Historical crack spread:")
        print(f"      Mean:    ${ch.mean():.2f}")
        print(f"      Current percentile: {(ch < crack.crack_spread).mean()*100:.0f}th")
    except Exception as e:
        crack = None
        print(f"    WARN: Could not compute crack spread: {e}")

    # ── Step 7: Plots ────────────────────────────────────────────
    print("\n[7] Generating plots ...")

    fig, axes = plt.subplots(2, 3, figsize=(20, 11))

    # 7a: WTI forward curve (real futures)
    ax = axes[0, 0]
    ax.plot(wti_curve.tenors_months, wti_curve.forward_prices,
            "o-", color="black", linewidth=2, markersize=4, label="Interpolated curve")
    # Mark observed contract points
    if wti_futures_obs:
        obs_t = sorted(wti_futures_obs.keys())
        obs_p = [wti_futures_obs[t] for t in obs_t]
        ax.scatter(obs_t, obs_p, color="red", s=60, zorder=5,
                   label="Observed contracts")
    ax.axhline(wti_spot, color="red", linestyle=":", alpha=0.5,
               label=f"Spot ${wti_spot:.2f}")
    ax.set_xlabel("Tenor (months)")
    ax.set_ylabel("$/barrel")
    ax.set_title(f"WTI Forward Curve ({wti_curve.contango_backwardation})")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 7b: Brent forward curve (real futures)
    ax = axes[0, 1]
    if brent_curve:
        ax.plot(brent_curve.tenors_months, brent_curve.forward_prices,
                "o-", color="darkgreen", linewidth=2, markersize=4,
                label="Interpolated curve")
        if brent_futures_obs:
            obs_t = sorted(brent_futures_obs.keys())
            obs_p = [brent_futures_obs[t] for t in obs_t]
            ax.scatter(obs_t, obs_p, color="red", s=60, zorder=5,
                       label="Observed contracts")
        ax.axhline(brent_spot, color="red", linestyle=":", alpha=0.5,
                    label=f"Spot ${brent_spot:.2f}")
        ax.set_title(f"Brent Forward Curve ({brent_curve.contango_backwardation})")
    ax.set_xlabel("Tenor (months)")
    ax.set_ylabel("$/barrel")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 7c: WTI & Brent price history
    ax = axes[0, 2]
    if "WTI" in prices.columns:
        prices["WTI"].dropna().plot(ax=ax, label="WTI", color="black", linewidth=1)
    if "Brent" in prices.columns:
        prices["Brent"].dropna().plot(ax=ax, label="Brent", color="darkgreen",
                                      linewidth=1)
    ax.set_title("WTI & Brent Price History")
    ax.set_ylabel("$/barrel")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 7d: WTI-Brent spread
    ax = axes[1, 0]
    if wb_spread is not None:
        ax.plot(wb_spread.index, wb_spread["spread"], color="navy", linewidth=1)
        ax.axhline(0, color="black", linewidth=0.5)
        ax.axhline(wb_spread["spread"].mean(), color="red", linestyle="--",
                    label=f"Mean ${wb_spread['spread'].mean():.2f}")
        ax.fill_between(wb_spread.index,
                         wb_spread["spread"].rolling(63).mean()
                         - 2 * wb_spread["spread"].rolling(63).std(),
                         wb_spread["spread"].rolling(63).mean()
                         + 2 * wb_spread["spread"].rolling(63).std(),
                         alpha=0.1, color="blue")
        ax.set_title("WTI - Brent Spread ($/bbl)")
        ax.set_ylabel("$/barrel")
        ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 7e: 3:2:1 Crack spread
    ax = axes[1, 1]
    if crack is not None:
        crack.history["crack_spread"].plot(ax=ax, color="brown", linewidth=1)
        ax.axhline(crack.history["crack_spread"].mean(), color="red",
                    linestyle="--",
                    label=f"Mean ${crack.history['crack_spread'].mean():.2f}")
        ax.set_title("3:2:1 Crack Spread ($/bbl)")
        ax.set_ylabel("$/barrel")
        ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 7f: Roll yield across curve
    ax = axes[1, 2]
    colors = ["green" if ry > 0 else "red" for ry in wti_curve.roll_yield_monthly]
    ax.bar(wti_curve.tenors_months, wti_curve.roll_yield_monthly * 100,
           color=colors, alpha=0.7)
    ax.set_xlabel("Tenor (months)")
    ax.set_ylabel("Monthly roll yield (%)")
    ax.set_title("WTI Roll Yield by Tenor\n(green = earn carry, red = pay carry)")
    ax.axhline(0, color="black", linewidth=0.5)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig_path = os.path.join(REPORT_DIR, "oil_forward_curves.png")
    fig.savefig(fig_path, dpi=150)
    plt.close()
    print(f"    Saved: {fig_path}")

    # ── Step 8: Save data ────────────────────────────────────────
    print("\n[8] Saving data ...")

    # Forward curve tables
    wti_df.to_csv(os.path.join(REPORT_DIR, "wti_forward_curve.csv"), index=False)
    if brent_curve:
        curve_to_dataframe(brent_curve).to_csv(
            os.path.join(REPORT_DIR, "brent_forward_curve.csv"), index=False)

    # Price history
    prices.to_csv(os.path.join(REPORT_DIR, "oil_prices.csv"))

    # Spreads
    if wb_spread is not None:
        wb_spread.to_csv(os.path.join(REPORT_DIR, "wti_brent_spread.csv"))
    if crack is not None:
        crack.history.to_csv(os.path.join(REPORT_DIR, "crack_spread.csv"))

    elapsed = time.time() - t0
    print(f"\n{'=' * 60}")
    print(f"  Pipeline complete in {elapsed:.1f}s")
    print(f"  All outputs in: {REPORT_DIR}/")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
