"""
Copper Forward Curve Construction

Builds a forward curve from observed futures prices using bootstrap + cubic
spline interpolation. Key concepts:
  - Contango: F > S (forward premium, storage costs dominate)
  - Backwardation: F < S (convenience yield dominates, physical tightness)
  - Convenience yield: y = r - ln(F/S)/T
  - Roll yield: return from rolling near-month to far-month contract
"""
import os
import hashlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

from config import (
    CACHE_DIR, REPORT_DIR, YAHOO_COPPER_TICKER, YAHOO_HISTORY_PERIOD,
    RISK_FREE_RATE, CONVENIENCE_YIELD, MAX_HEDGE_TENOR_MONTHS,
)


@dataclass
class ForwardCurve:
    observation_date: pd.Timestamp
    spot: float
    tenors_months: np.ndarray          # [1, 2, 3, ..., 24]
    forward_prices: np.ndarray         # Interpolated forward prices per tenor
    futures_prices: dict               # {tenor_months: observed_price} (sparse)
    contango_backwardation: str        # "contango" or "backwardation"
    carry: float                       # Annualized carry (front-back spread / spot)
    implied_convenience_yield: float   # Implied from near-month future


def _cache_key(ticker: str, period: str) -> str:
    h = hashlib.md5(f"{ticker}_{period}".encode()).hexdigest()[:8]
    return f"copper_price_{ticker.replace('=', '')}_{period}_{h}.parquet"


def fetch_copper_futures_curve():
    contracts = {
        1: 'HGK26.CMX',    # nearest
        3: 'HGN26.CMX',
        5: 'HGU26.CMX',
        8: 'HGZ26.CMX',
        11: 'HGH27.CMX',
        13: 'HGK27.CMX',
        15: 'HGN27.CMX',
        20: 'HGZ27.CMX',
    }
    
    futures_obs = {}
    for tenor, ticker in contracts.items():
        df = fetch_copper_price_history(ticker=ticker, period="5d")
        if not df.empty:
            futures_obs[tenor] = df["Close"].iloc[-1] * 2204.62  # Convert to $/tonne
            print(f"  {tenor}M future: ${futures_obs[tenor]:.2f}/t")
        else:
            print(f"  Warning: No data for {ticker}")
    return futures_obs
    

def fetch_copper_price_history(
    ticker: str = YAHOO_COPPER_TICKER,
    period: str = YAHOO_HISTORY_PERIOD,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Fetch copper futures price history via yfinance.

    Returns DataFrame with columns: [Open, High, Low, Close, Volume].
    Prices are in USD/lb (COMEX HG contract). Multiply by 2204.62 for $/tonne.
    """
    cache_file = os.path.join(CACHE_DIR, _cache_key(ticker, period))

    if use_cache and os.path.exists(cache_file):
        df = pd.read_parquet(cache_file)
        age_hours = (pd.Timestamp.now() - pd.Timestamp(os.path.getmtime(cache_file),
                     unit="s")).total_seconds() / 3600
        print(f"  [cache] Loaded {len(df)} rows from {cache_file} "
              f"(age: {age_hours:.1f}h)")
        return df

    import yfinance as yf
    print(f"  [fetch] Downloading {ticker} history ({period})...")
    tk = yf.Ticker(ticker)
    df = tk.history(period=period)

    if df.empty:
        raise ValueError(f"No data returned for {ticker}")

    df.index = pd.to_datetime(df.index).tz_localize(None)
    df = df[["Open", "High", "Low", "Close", "Volume"]]
    df.to_parquet(cache_file)
    print(f"  [cache] Saved {len(df)} rows to {cache_file}")
    return df


def _cost_of_carry_forward(
    spot: float,
    tenor_months: int,
    r: float = RISK_FREE_RATE,
    y: float = CONVENIENCE_YIELD,
) -> float:
    """Cost-of-carry model: F = S * exp((r - y) * T)."""
    T = tenor_months / 12.0
    return spot * np.exp((r - y) * T)


def build_forward_curve(
    spot: float,
    observation_date: pd.Timestamp = None,
    futures_obs: dict = None,
    r: float = RISK_FREE_RATE,
    max_tenor: int = MAX_HEDGE_TENOR_MONTHS,
) -> ForwardCurve:
    """Build a forward curve from spot price and optional observed futures.

    If futures_obs is provided (e.g., {3: 9450, 6: 9520, 12: 9600} in $/tonne),
    uses cubic spline through observed points + cost-of-carry extrapolation.
    Otherwise, uses pure cost-of-carry model.

    Args:
        spot: Current spot/near-month price ($/tonne)
        observation_date: Date of observation
        futures_obs: Optional dict of {tenor_months: observed_price}
        r: Risk-free rate
        max_tenor: Maximum tenor in months
    """
    if observation_date is None:
        observation_date = pd.Timestamp.now().normalize()
    print(f"Building forward curve for {observation_date.date()} with spot ${spot:.2f}/t")

    tenors = np.arange(1, max_tenor + 1)
    print(f"futures_obs: {futures_obs}")

    if futures_obs and len(futures_obs) >= 2:
        # Bootstrap: interpolate between observed futures, extrapolate beyond
        obs_tenors = np.array(sorted(futures_obs.keys()))
        obs_prices = np.array([futures_obs[t] for t in obs_tenors])

        # Add spot as anchor point at tenor=0
        all_tenors = np.concatenate([[0], obs_tenors])
        all_prices = np.concatenate([[spot], obs_prices])
        print(f"  Observed tenors: {obs_tenors}M, prices: {obs_prices}")

        # Cubic spline for interpolation region
        cs = CubicSpline(all_tenors, all_prices, bc_type="natural")

        forward_prices = np.empty(len(tenors))
        for i, t in enumerate(tenors):
            if t <= obs_tenors.max():
                forward_prices[i] = cs(t)
            else:
                # Extrapolate using cost-of-carry from last observed point
                last_obs_t = obs_tenors.max()
                last_obs_p = futures_obs[int(last_obs_t)]
                dt = (t - last_obs_t) / 12.0
                # Infer convenience yield from last two observed points
                print(f"dt = {dt:.3f}:  Extrapolating beyond {last_obs_t}M from price {last_obs_p:.2f} at tenor {last_obs_t}M")
                y_impl = _infer_convenience_yield(spot, last_obs_p, last_obs_t, r)
                forward_prices[i] = last_obs_p * np.exp((r - y_impl) * dt)
    else:
        # Pure cost-of-carry
        forward_prices = np.array([
            _cost_of_carry_forward(spot, t, r, CONVENIENCE_YIELD)
            for t in tenors
        ])

    # Determine contango vs backwardation
    near = forward_prices[0]
    far = forward_prices[min(11, len(forward_prices) - 1)]  # 12-month
    print(f"  Near-month forward: ${near:.2f}/t, 12M forward: ${far:.2f}/t, len is {len(forward_prices)}")
    structure = "contango" if far > near else "backwardation"

    # Annualized carry
    carry = (far / spot - 1.0) * (12.0 / min(12, len(forward_prices)))

    # Implied convenience yield from 3-month forward
    y_implied = _infer_convenience_yield(spot, forward_prices[2], 3, r)

    return ForwardCurve(
        observation_date=observation_date,
        spot=spot,
        tenors_months=tenors,
        forward_prices=forward_prices,
        futures_prices=futures_obs or {},
        contango_backwardation=structure,
        carry=carry,
        implied_convenience_yield=y_implied,
    )


def _infer_convenience_yield(
    spot: float, forward: float, tenor_months: int, r: float,
) -> float:
    """Implied convenience yield: y = r - ln(F/S) / T."""
    T = tenor_months / 12.0
    if T <= 0 or spot <= 0 or forward <= 0:
        return CONVENIENCE_YIELD
    return r - np.log(forward / spot) / T


def build_historical_curves(
    price_df: pd.DataFrame,
    r: float = RISK_FREE_RATE,
    max_tenor: int = MAX_HEDGE_TENOR_MONTHS,
    resample: str = "ME",
) -> list[ForwardCurve]:
    """Build monthly forward curves from historical price data.

    Uses cost-of-carry model with spot = Close price on each date.
    In practice you'd use actual futures term structure; this is a
    simplification for demonstration.
    """
    monthly = price_df.resample(resample).last().dropna(subset=["Close"])
    curves = []

    for date, row in monthly.iterrows():
        spot = row["Close"]
        curve = build_forward_curve(
            spot=spot,
            observation_date=pd.Timestamp(date),
            r=r,
            max_tenor=max_tenor,
        )
        curves.append(curve)

    print(f"  Built {len(curves)} monthly forward curves "
          f"({monthly.index[0]:%Y-%m} to {monthly.index[-1]:%Y-%m})")
    return curves


def curve_to_dataframe(curve: ForwardCurve) -> pd.DataFrame:
    """Convert a ForwardCurve to a display-friendly DataFrame."""
    return pd.DataFrame({
        "tenor_months": curve.tenors_months,
        "forward_price": curve.forward_prices,
        "premium_to_spot_pct": (curve.forward_prices / curve.spot - 1) * 100,
    })


# price_df = fetch_copper_price_history()
# print(f"Latest price: {price_df['Close'].iloc[-1]:.2f} USD/lb ")
# print(f"price history: {price_df.index[0].date()} to {price_df.index[-1].date()} ")
# print(f"price head: \n{price_df.head()}")

# spot = price_df["Close"].iloc[-1] * 2204.62  # Convert to $/tonne
# print(f"Latest spot price: {spot:.2f} USD/tonne")
# curve = build_forward_curve(spot=spot)

# print(f"Spot: ${curve.spot:,.0f}/t")
# print(f"3M forward: ${curve.forward_prices[2]:,.0f}/t")
# print(f"12M forward: ${curve.forward_prices[11]:,.0f}/t")
# print(f"Structure: {curve.contango_backwardation}")
# print(f"Carry: {curve.carry*100:.2f}%")
# print(f"Implied convenience yield: {curve.implied_convenience_yield*100:.2f}%")


# curve_2 = build_forward_curve(spot=9400, futures_obs={3: 9450, 6: 9520, 12: 9600})
# print(f"\nWith observed futures: {curve_to_dataframe(curve_2)}")

obs_current = fetch_copper_futures_curve()
curve = build_forward_curve(spot=5.6355*2204.62 , futures_obs=obs_current)
print(f"Spot: ${curve.spot:,.0f}/t")
print(f"3M forward: ${curve.forward_prices[2]:,.0f}/t")
print(f"12M forward: ${curve.forward_prices[11]:,.0f}/t")
print(f"Structure: {curve.contango_backwardation}")
print(f"Carry: {curve.carry*100:.2f}%")
print(f"Implied convenience yield: {curve.implied_convenience_yield*100:.2f}%")
print(f"\nWith observed futures: {curve_to_dataframe(curve)}")

# --- Plot Forward Curve ---
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Plot 1: Forward curve ($/tonne)
ax = axes[0]
ax.plot(curve.tenors_months, curve.forward_prices, 'b-o', markersize=4, linewidth=2,
        label='Interpolated curve')
# Mark observed futures
if curve.futures_prices:
    obs_t = sorted(curve.futures_prices.keys())
    obs_p = [curve.futures_prices[t] for t in obs_t]
    ax.plot(obs_t, obs_p, 'rs', markersize=10, label='Observed futures', zorder=5)
# Mark spot
ax.axhline(curve.spot, color='green', linestyle='--', alpha=0.5, label=f'Spot ${curve.spot:,.0f}')
ax.set_xlabel('Tenor (months)')
ax.set_ylabel('Price ($/tonne)')
ax.set_title(f'Copper Forward Curve ({curve.observation_date.date()})\n'
             f'{curve.contango_backwardation.upper()} | Carry: {curve.carry*100:.2f}% | '
             f'Conv. Yield: {curve.implied_convenience_yield*100:.2f}%')
ax.legend()
ax.grid(True, alpha=0.3)

# Plot 2: Premium to spot (%)
ax = axes[1]
premium_pct = (curve.forward_prices / curve.spot - 1) * 100
ax.bar(curve.tenors_months, premium_pct, color=['red' if p > 0 else 'green' for p in premium_pct],
       alpha=0.7)
ax.axhline(0, color='black', linewidth=0.5)
ax.set_xlabel('Tenor (months)')
ax.set_ylabel('Premium to Spot (%)')
ax.set_title('Forward Premium / Discount to Spot')
ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
fig_path = os.path.join(REPORT_DIR, 'copper_forward_curve.png')
fig.savefig(fig_path, dpi=150)
plt.close()
print(f"\nPlot saved: {fig_path}")
