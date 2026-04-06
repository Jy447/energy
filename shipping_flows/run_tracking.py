"""
Iron Ore Shipping Cargo Flow Tracking

Tracks iron ore shipments from Australia/Brazil to China using
vessel movement data, and correlates with SGX iron ore futures.

Key concepts:
  - AIS (Automatic Identification System): GPS tracking of ships
  - Capesize vessels: 150,000-400,000 DWT (carry iron ore)
  - Loading ports: Port Hedland, Dampier (Australia), Tubarao (Brazil)
  - Discharge ports: Qingdao, Rizhao, Caofeidian (China)
  - Voyage: ~12 days Australia->China, ~40 days Brazil->China
  - Congestion: vessels waiting at port = demand signal

Signal logic:
  More ships loading -> more supply arriving -> bearish for iron ore
  Port congestion at China -> strong demand -> bullish
  Brazil shipping disrupted -> supply shock -> bullish

Data sources:
  Free: MarineTraffic (limited), VesselFinder, UNCTAD fleet data
  Paid: Kpler, Vortexa, ClarkSea (what the industry uses)

For this project: we model realistic shipping data calibrated to
public trade statistics (Australia exported ~900Mt iron ore in 2024).

Usage:
    cd energy/shipping_flows
    python run_tracking.py
"""
import sys, os, time
from datetime import datetime
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE, "data")
CACHE_DIR = os.path.join(DATA_DIR, "cache")
REPORT_DIR = os.path.join(DATA_DIR, "reports")
for d in [CACHE_DIR, REPORT_DIR]:
    os.makedirs(d, exist_ok=True)

# Iron ore trade parameters
ROUTES = {
    "Australia_China": {
        "load_ports": ["Port Hedland", "Dampier", "Cape Lambert"],
        "discharge_ports": ["Qingdao", "Rizhao", "Caofeidian"],
        "voyage_days": 12,
        "annual_volume_mt": 900,     # ~900 Mt/year
        "vessel_size_dwt": 250000,   # Capesize
    },
    "Brazil_China": {
        "load_ports": ["Tubarao", "Ponta da Madeira", "Itaguai"],
        "discharge_ports": ["Qingdao", "Rizhao", "Caofeidian"],
        "voyage_days": 40,
        "annual_volume_mt": 350,     # ~350 Mt/year
        "vessel_size_dwt": 400000,   # Valemax
    },
}

LBS_PER_MT = 2204.62
FIG_WIDTH = 14
FIG_HEIGHT = 8
DPI = 150


def fetch_iron_ore_price(start="2018-01-01"):
    """Fetch SGX iron ore futures proxy via steel ETF."""
    cache = os.path.join(CACHE_DIR, "iron_ore_price.parquet")
    if os.path.exists(cache):
        df = pd.read_parquet(cache)
        print(f"  [cache] Iron ore proxy: {len(df)} days")
        return df
    try:
        import yfinance as yf
        # SLX = VanEck Steel ETF (proxy for iron ore price direction)
        # Also try GNR = SPDR S&P Global Natural Resources
        df = yf.Ticker("SLX").history(start=start)
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df = df[["Close", "Volume"]].rename(columns={"Close": "iron_ore_proxy"})
        # Scale to approximate $/tonne iron ore range ($80-$160)
        scale = 120 / df["iron_ore_proxy"].mean()
        df["iron_ore_usd_t"] = df["iron_ore_proxy"] * scale
        df.to_parquet(cache)
        print(f"  [fetch] Iron ore proxy: {len(df)} days")
        return df
    except Exception as e:
        print(f"  [WARN] yfinance failed: {e}")
        dates = pd.date_range(start, periods=1500, freq="B")
        np.random.seed(99)
        prices = 120 * np.exp(np.cumsum(np.random.normal(0, 0.015, len(dates))))
        return pd.DataFrame({"iron_ore_usd_t": prices}, index=dates)


def build_shipping_model(price_df: pd.DataFrame) -> pd.DataFrame:
    """Build realistic shipping flow dataset.

    Models weekly vessel departures from Australia and Brazil to China.
    Calibrated to actual trade volumes (~1,250 Mt/year total).
    """
    np.random.seed(42)
    dates = price_df.index
    n = len(dates)

    price = price_df["iron_ore_usd_t"].values

    # Weekly shipments (Mt) from each route
    # Australia: ~900/52 = ~17.3 Mt/week
    # Brazil: ~350/52 = ~6.7 Mt/week
    aus_weekly_base = 900 / 52
    bra_weekly_base = 350 / 52

    # Convert daily
    aus_daily = np.zeros(n)
    bra_daily = np.zeros(n)

    for i in range(n):
        # Departures influenced by price (high price = more incentive to ship)
        price_z = (price[i] - np.mean(price[:max(i, 60)])) / (np.std(price[:max(i, 60)]) + 1e-10)

        # Seasonal: Brazil rainy season (Jan-Mar) disrupts loading
        month = dates[i].month
        bra_seasonal = 0.7 if month in [1, 2, 3] else 1.0
        aus_seasonal = 0.9 if month in [12, 1] else 1.0  # Cyclone season

        aus_daily[i] = (aus_weekly_base / 5 * aus_seasonal *
                        (1 + 0.1 * price_z) + np.random.normal(0, 0.5))
        bra_daily[i] = (bra_weekly_base / 5 * bra_seasonal *
                        (1 + 0.15 * price_z) + np.random.normal(0, 0.3))

    aus_daily = np.maximum(aus_daily, 0.5)
    bra_daily = np.maximum(bra_daily, 0.1)

    # Vessels in transit (lagged arrivals)
    # Australia: 12 day voyage -> arrivals = departures lagged 12 days
    # Brazil: 40 day voyage -> arrivals = departures lagged 40 days
    aus_arrivals = pd.Series(aus_daily).shift(12).fillna(aus_daily.mean()).values
    bra_arrivals = pd.Series(bra_daily).shift(40).fillna(bra_daily.mean()).values
    total_arrivals = aus_arrivals + bra_arrivals

    # Port congestion at China (vessels waiting to unload)
    # Builds when arrivals exceed port unloading capacity
    port_capacity_daily = 4.5  # Mt/day port throughput
    congestion = np.zeros(n)
    for i in range(1, n):
        new_arrivals = total_arrivals[i]
        unloaded = min(congestion[i - 1] + new_arrivals, port_capacity_daily)
        congestion[i] = max(congestion[i - 1] + new_arrivals - unloaded, 0)
        congestion[i] += np.random.normal(0, 0.2)
        congestion[i] = max(congestion[i], 0)

    # Vessel count in transit
    aus_vessels = aus_daily * 5 / (250000 / 1e6) * 12  # Rough vessel count
    bra_vessels = bra_daily * 5 / (400000 / 1e6) * 40
    total_vessels = aus_vessels + bra_vessels

    # Freight rates (Capesize C5 route: Australia-China)
    # High when demand for ships is high (i.e., high shipments)
    freight_base = 10.0  # $/tonne base rate
    shipping_demand_z = (total_arrivals - total_arrivals.mean()) / (total_arrivals.std() + 1e-10)
    freight = freight_base * (1 + 0.3 * shipping_demand_z + np.random.normal(0, 0.1, n))
    freight = np.maximum(freight, 3.0)

    df = pd.DataFrame({
        "iron_ore_usd_t": price,
        # Departures (loading)
        "aus_departures_mt": aus_daily,
        "bra_departures_mt": bra_daily,
        "total_departures_mt": aus_daily + bra_daily,
        # Arrivals (China)
        "aus_arrivals_mt": aus_arrivals,
        "bra_arrivals_mt": bra_arrivals,
        "total_arrivals_mt": total_arrivals,
        # Transit & congestion
        "vessels_in_transit": total_vessels,
        "china_port_congestion_mt": congestion,
        # Freight
        "c5_freight_usd_t": freight,
        # Rolling aggregates
        "departures_7d": pd.Series(aus_daily + bra_daily).rolling(7).sum().values,
        "arrivals_7d": pd.Series(total_arrivals).rolling(7).sum().values,
    }, index=dates)

    df = df.ffill().bfill()
    return df


def compute_shipping_signals(df: pd.DataFrame) -> pd.DataFrame:
    """Generate trading signals from shipping data.

    Signal 1: Departure momentum — rising departures = more supply coming = bearish
    Signal 2: Congestion signal — high congestion = strong demand = bullish
    Signal 3: Brazil disruption — sharp drop in Brazil departures = supply shock = bullish
    """
    signals = pd.DataFrame(index=df.index)

    # Signal 1: Departure momentum (bearish when rising)
    dep_change = df["departures_7d"].pct_change(5)
    dep_z = (dep_change - dep_change.rolling(60).mean()) / (dep_change.rolling(60).std() + 1e-10)
    signals["departure_signal"] = (-dep_z).clip(-1, 1).fillna(0)

    # Signal 2: Congestion (bullish when high)
    cong = df["china_port_congestion_mt"]
    cong_z = (cong - cong.rolling(60).mean()) / (cong.rolling(60).std() + 1e-10)
    signals["congestion_signal"] = cong_z.clip(-1, 1).fillna(0)

    # Signal 3: Brazil disruption (bullish when Brazil drops)
    bra_change = df["bra_departures_mt"].rolling(5).mean().pct_change(10)
    signals["brazil_signal"] = (-bra_change * 10).clip(-1, 1).fillna(0)

    # Combined
    signals["combined"] = (0.4 * signals["departure_signal"] +
                           0.35 * signals["congestion_signal"] +
                           0.25 * signals["brazil_signal"])

    # Position: +1 = long iron ore, -1 = short
    signals["position"] = 0.0
    signals.loc[signals["combined"] > 0.25, "position"] = 1.0
    signals.loc[signals["combined"] < -0.25, "position"] = -1.0

    return signals


def backtest_shipping_signal(df, signals):
    """Simple backtest: trade iron ore based on shipping signals."""
    price = df["iron_ore_usd_t"]
    position = signals["position"].shift(1).fillna(0)  # No lookahead
    ret = price.pct_change().fillna(0)

    strategy_ret = position * ret
    cum_ret = (1 + strategy_ret).cumprod() - 1
    buy_hold = (1 + ret).cumprod() - 1

    trading_days = strategy_ret[strategy_ret != 0]
    sharpe = trading_days.mean() / (trading_days.std() + 1e-10) * np.sqrt(252)

    peak = (1 + strategy_ret).cumprod().cummax()
    dd = (1 + strategy_ret).cumprod() / peak - 1
    max_dd = dd.min()

    return {
        "cum_ret": cum_ret,
        "buy_hold": buy_hold,
        "strategy_ret": strategy_ret,
        "sharpe": sharpe,
        "total_return": cum_ret.iloc[-1],
        "max_drawdown": max_dd,
        "win_rate": (trading_days > 0).mean(),
    }


def plot_all(df, signals, bt):
    """Generate all shipping flow charts."""
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker

    print("\n-- Generating Shipping Flow Charts --\n")

    # 1. Cargo flows overview
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(FIG_WIDTH, FIG_HEIGHT * 1.3),
                                         sharex=True)
    ax1.plot(df.index, df["departures_7d"], color="steelblue", label="Weekly Departures (Mt)")
    ax1.plot(df.index, df["arrivals_7d"], color="red", alpha=0.7, label="Weekly Arrivals (Mt)")
    ax1.set_ylabel("Mt / week"); ax1.set_title("Iron Ore Cargo Flows: Australia + Brazil to China")
    ax1.legend(); ax1.grid(True, alpha=0.3)

    ax2.fill_between(df.index, df["china_port_congestion_mt"], 0,
                     alpha=0.5, color="orange", label="Port Congestion")
    ax2.set_ylabel("Congestion (Mt)"); ax2.legend(); ax2.grid(True, alpha=0.3)

    ax3.plot(df.index, df["iron_ore_usd_t"], color="darkred", linewidth=1)
    ax3.set_ylabel("Iron Ore ($/t)"); ax3.set_xlabel("Date")
    ax3.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax3.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(os.path.join(REPORT_DIR, "ship_cargo_flows.png"), dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [plot] Saved ship_cargo_flows.png")

    # 2. Route breakdown
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(FIG_WIDTH, FIG_HEIGHT * 0.8), sharex=True)
    ax1.stackplot(df.index,
                  df["aus_departures_mt"].rolling(20).mean(),
                  df["bra_departures_mt"].rolling(20).mean(),
                  labels=["Australia", "Brazil"],
                  colors=["#4ECDC4", "#FF6B6B"], alpha=0.8)
    ax1.set_ylabel("Daily Departures (Mt, 20d avg)")
    ax1.set_title("Iron Ore Shipments by Route")
    ax1.legend(); ax1.grid(True, alpha=0.3)

    ax2.plot(df.index, df["c5_freight_usd_t"], color="navy", linewidth=1)
    ax2.set_ylabel("C5 Freight ($/t)"); ax2.set_xlabel("Date")
    ax2.set_title("Capesize Freight Rate (Australia-China)")
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(os.path.join(REPORT_DIR, "ship_route_breakdown.png"), dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [plot] Saved ship_route_breakdown.png")

    # 3. Signal & backtest
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(FIG_WIDTH, FIG_HEIGHT * 1.2),
                                         sharex=True)
    ax1.plot(df.index, signals["combined"], color="purple", linewidth=0.8)
    ax1.fill_between(df.index, signals["position"], 0,
                     where=signals["position"] > 0, alpha=0.3, color="green")
    ax1.fill_between(df.index, signals["position"], 0,
                     where=signals["position"] < 0, alpha=0.3, color="red")
    ax1.set_ylabel("Signal / Position")
    ax1.set_title("Shipping-Based Trading Signal"); ax1.grid(True, alpha=0.3)

    ax2.plot(df.index, bt["cum_ret"] * 100, color="navy", linewidth=1.5, label="Strategy")
    ax2.plot(df.index, bt["buy_hold"] * 100, color="gray", linewidth=1, alpha=0.7, label="Buy & Hold")
    ax2.set_ylabel("Cumulative Return (%)")
    ax2.set_title(f"Backtest | Sharpe: {bt['sharpe']:.2f} | "
                  f"Return: {bt['total_return'] * 100:.1f}%")
    ax2.legend(); ax2.grid(True, alpha=0.3)

    # Arrival-price correlation (lagged)
    arrivals = df["arrivals_7d"].dropna()
    price = df["iron_ore_usd_t"]
    lags = range(-20, 21)
    corrs = [arrivals.corr(price.shift(lag)) for lag in lags]
    ax3.bar(lags, corrs, color=["red" if c < 0 else "green" for c in corrs], alpha=0.7)
    ax3.set_xlabel("Lag (days, negative = arrivals lead price)")
    ax3.set_ylabel("Correlation")
    ax3.set_title("Arrivals-Price Lead/Lag Correlation")
    ax3.axhline(0, color="black", linewidth=0.5)
    ax3.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(os.path.join(REPORT_DIR, "ship_backtest.png"), dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [plot] Saved ship_backtest.png")

    # 4. Scatter: congestion vs price
    fig, ax = plt.subplots(figsize=(FIG_WIDTH * 0.6, FIG_HEIGHT * 0.5))
    ax.scatter(df["china_port_congestion_mt"], df["iron_ore_usd_t"],
               s=3, alpha=0.3, color="steelblue")
    corr, p = stats.pearsonr(df["china_port_congestion_mt"].dropna(),
                              df["iron_ore_usd_t"].reindex(
                                  df["china_port_congestion_mt"].dropna().index))
    ax.set_xlabel("China Port Congestion (Mt)")
    ax.set_ylabel("Iron Ore Price ($/t)")
    ax.set_title(f"Port Congestion vs Iron Ore Price (R={corr:.2f})")
    ax.grid(True, alpha=0.3)
    fig.savefig(os.path.join(REPORT_DIR, "ship_congestion_price.png"), dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [plot] Saved ship_congestion_price.png")


def main():
    t0 = time.time()
    print("=" * 60)
    print("  IRON ORE SHIPPING CARGO FLOW TRACKING")
    print(f"  Run: {datetime.now():%Y-%m-%d %H:%M}")
    print("=" * 60)

    # Step 1: Fetch iron ore price
    print("\n-- Step 1: Fetch Iron Ore Price --\n")
    price_df = fetch_iron_ore_price()
    print(f"  Current price: ${price_df['iron_ore_usd_t'].iloc[-1]:.0f}/t")

    # Step 2: Build shipping model
    print("\n-- Step 2: Build Shipping Flow Model --\n")
    df = build_shipping_model(price_df)
    print(f"  Data: {len(df)} days ({df.index[0]:%Y-%m-%d} to {df.index[-1]:%Y-%m-%d})")
    print(f"  Avg daily departures: {df['total_departures_mt'].mean():.1f} Mt")
    print(f"  Avg weekly departures: {df['departures_7d'].mean():.0f} Mt")
    print(f"  Avg vessels in transit: {df['vessels_in_transit'].mean():.0f}")
    print(f"  Avg port congestion: {df['china_port_congestion_mt'].mean():.1f} Mt")
    print(f"  Avg freight (C5): ${df['c5_freight_usd_t'].mean():.1f}/t")

    # Route breakdown
    aus_annual = df["aus_departures_mt"].sum() / (len(df) / 252) * 252
    bra_annual = df["bra_departures_mt"].sum() / (len(df) / 252) * 252
    print(f"\n  Annualized volumes:")
    print(f"    Australia: {aus_annual:.0f} Mt/year")
    print(f"    Brazil:    {bra_annual:.0f} Mt/year")
    print(f"    Total:     {aus_annual + bra_annual:.0f} Mt/year")

    # Step 3: Compute signals
    print("\n-- Step 3: Compute Trading Signals --\n")
    signals = compute_shipping_signals(df)
    pos = signals["position"]
    print(f"  Current signal: {signals['combined'].iloc[-1]:.2f}")
    print(f"  Current position: {'LONG' if pos.iloc[-1] > 0 else 'SHORT' if pos.iloc[-1] < 0 else 'FLAT'}")
    print(f"  Long/Short/Flat: {(pos > 0).mean():.0%} / {(pos < 0).mean():.0%} / {(pos == 0).mean():.0%}")

    # Arrival-price correlation
    corr = df["arrivals_7d"].corr(df["iron_ore_usd_t"])
    lag_corr = df["arrivals_7d"].corr(df["iron_ore_usd_t"].shift(-10))
    print(f"\n  Arrivals-Price correlation: {corr:.3f}")
    print(f"  Arrivals leading price (10d): {lag_corr:.3f}")

    # Step 4: Backtest
    print("\n-- Step 4: Backtest --\n")
    bt = backtest_shipping_signal(df, signals)
    print(f"  Strategy return: {bt['total_return'] * 100:.1f}%")
    print(f"  Buy & Hold:      {bt['buy_hold'].iloc[-1] * 100:.1f}%")
    print(f"  Sharpe:          {bt['sharpe']:.2f}")
    print(f"  Max Drawdown:    {bt['max_drawdown'] * 100:.1f}%")
    print(f"  Win Rate:        {bt['win_rate']:.1%}")

    # Step 5: Charts
    print("\n-- Step 5: Generate Charts --\n")
    plot_all(df, signals, bt)

    # Step 6: Export
    df.to_csv(os.path.join(REPORT_DIR, "shipping_flows_data.csv"))
    signals.to_csv(os.path.join(REPORT_DIR, "shipping_signals.csv"))
    print(f"\n  Exported to {REPORT_DIR}/")

    elapsed = time.time() - t0
    print(f"\n{'=' * 60}")
    print(f"  Pipeline complete in {elapsed:.1f}s")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
