"""
Commodity Options Analytics — Main Pipeline

Usage:
    cd energy/options_analytics
    python run_analytics.py
"""
import sys, os, time
from datetime import datetime
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import REPORT_DIR, RISK_FREE_RATE, LBS_PER_MT


def main():
    t0 = time.time()
    print("=" * 60)
    print("  COPPER OPTIONS ANALYTICS")
    print(f"  Run: {datetime.now():%Y-%m-%d %H:%M}")
    print("=" * 60)

    from vol_analysis import (
        fetch_copper_data, compute_realized_vol, compute_vol_cone,
        build_synthetic_vol_surface, compute_greeks_surface, compute_skew_metrics,
        fetch_real_option_chain, extract_real_vol_surface,
    )

    # Step 1: Fetch data
    print("\n-- Step 1: Fetch Copper Data --")
    df = fetch_copper_data()
    close = df["Close"]
    spot_lb = close.iloc[-1]
    spot_mt = spot_lb * LBS_PER_MT
    print(f"  Spot: ${spot_lb:.4f}/lb = ${spot_mt:,.0f}/tonne")

    # Step 2: Historical vol
    print("\n-- Step 2: Historical Realized Volatility --")
    rvol = compute_realized_vol(close)
    for col in rvol.columns:
        print(f"  {col}: {rvol[col].iloc[-1] * 100:.1f}% (current)")

    # Step 3: Vol cone
    print("\n-- Step 3: Volatility Cone --")
    vol_cone = compute_vol_cone(close)
    print(vol_cone.to_string(float_format="{:.1%}".format))

    # Step 4a: Try REAL option chain data first
    print("\n-- Step 4a: Fetch Real Option Chains --")
    chains = fetch_real_option_chain()
    real_surface = None
    if chains:
        real_surface = extract_real_vol_surface(chains, spot_lb)
        if not real_surface.empty:
            print(f"\n  REAL market data available!")
            print(f"  {len(real_surface)} implied vol data points from market")
        else:
            real_surface = None

    # Step 4b: Build synthetic vol surface (always, as comparison)
    print("\n-- Step 4b: Implied Vol Surface (Synthetic) --")
    base_vol = rvol["rvol_63d"].iloc[-1]  # Use 3M realized as base
    vol_surface = build_synthetic_vol_surface(spot_mt, base_vol)
    print(f"  Base vol: {base_vol * 100:.1f}%")
    print(f"  Surface: {len(vol_surface)} points "
          f"({len(vol_surface['moneyness'].unique())} strikes x "
          f"{len(vol_surface['expiry_months'].unique())} expiries)")

    if real_surface is not None:
        real_path = os.path.join(REPORT_DIR, "oa_real_vol_surface.csv")
        real_surface.to_csv(real_path, index=False)
        print(f"\n  Saved real market IV data to {real_path}")

    # ATM term structure
    atm = vol_surface[vol_surface["moneyness"] == 1.0]
    print("\n  ATM Vol Term Structure:")
    for _, row in atm.iterrows():
        print(f"    {int(row['expiry_months']):2d}M: {row['implied_vol'] * 100:.1f}%")

    # Step 5: Skew analysis
    print("\n-- Step 5: Skew Analysis --")
    skew_df = compute_skew_metrics(vol_surface)
    print(skew_df.to_string(float_format="{:.4f}".format))

    # Step 6: Greeks
    print("\n-- Step 6: Greeks Dashboard --")
    strike = spot_mt  # ATM
    T = 0.25  # 3-month option
    greeks_df = compute_greeks_surface(spot_mt, strike, T, base_vol)
    print(f"  ATM 3M Greeks (spot=${spot_mt:,.0f}, K=${strike:,.0f}):")
    atm_row = greeks_df.iloc[len(greeks_df) // 2]
    print(f"    Delta: {atm_row['delta_call']:.4f}")
    print(f"    Gamma: {atm_row['gamma']:.6f}")
    print(f"    Vega:  {atm_row['vega']:.2f} $/1%vol")
    print(f"    Theta: {atm_row['theta_call']:.2f} $/day")

    # Step 7: Charts
    print("\n-- Step 7: Generate Charts --")
    from visualize import generate_all_charts
    generate_all_charts(vol_cone, vol_surface, rvol, greeks_df, skew_df, strike, T)

    # Step 8: Export
    vol_surface.to_csv(os.path.join(REPORT_DIR, "oa_vol_surface.csv"), index=False)
    skew_df.to_csv(os.path.join(REPORT_DIR, "oa_skew_metrics.csv"), index=False)
    vol_cone.to_csv(os.path.join(REPORT_DIR, "oa_vol_cone.csv"))

    elapsed = time.time() - t0
    print(f"\n{'=' * 60}")
    print(f"  Pipeline complete in {elapsed:.1f}s")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
