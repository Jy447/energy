"""
Oil Forward Curve Construction (WTI & Brent)

Builds forward curves from observed futures prices using bootstrap + cubic
spline interpolation. Also fetches the full term structure by downloading
multiple contract months.

Key differences from copper:
  - Oil trades in $/barrel (not $/lb or $/tonne)
  - WTI = Nymex (Cushing, Oklahoma delivery), Brent = ICE (North Sea)
  - Oil curve shape driven by: inventory levels, OPEC policy, storage costs
  - Contango = excess supply / storage play; Backwardation = tight physical
  - Crack spread (crude vs products) is a key refiner metric

Usage:
    from forward_curve import fetch_oil_prices, build_oil_forward_curve
    prices = fetch_oil_prices()
    curve = build_oil_forward_curve("WTI", spot=prices["WTI"].iloc[-1])
"""
import os
import hashlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

import yfinance as yf

from config import (
    CACHE_DIR, TICKERS, HISTORY_PERIOD,
    RISK_FREE_RATE, CONVENIENCE_YIELD_WTI, CONVENIENCE_YIELD_BRENT,
    MAX_HEDGE_TENOR_MONTHS,
    CRACK_RATIO_GASOLINE, CRACK_RATIO_HEATING_OIL, CRACK_RATIO_CRUDE,
    GASOLINE_GAL_PER_BBL, HEATING_OIL_GAL_PER_BBL,
)

# ── Futures Contract Tickers (Yahoo Finance) ─────────────────────────────────
# Month codes: F=Jan G=Feb H=Mar J=Apr K=May M=Jun N=Jul Q=Aug U=Sep V=Oct X=Nov Z=Dec
# WTI: CLX26.NYM  Brent: BZX26.NYM
# Tenor = months from now (approximate, depends on current date)

MONTH_CODES = ['F', 'G', 'H', 'J', 'K', 'M', 'N', 'Q', 'U', 'V', 'X', 'Z']

# WTI contract strip: {approximate_tenor_months: ticker}
WTI_CONTRACTS = {
    1:  'CLK26.NYM',    # May 2026
    2:  'CLM26.NYM',    # Jun 2026
    3:  'CLN26.NYM',    # Jul 2026
    4:  'CLQ26.NYM',    # Aug 2026
    5:  'CLU26.NYM',    # Sep 2026
    6:  'CLV26.NYM',    # Oct 2026
    7:  'CLX26.NYM',    # Nov 2026
    8:  'CLZ26.NYM',    # Dec 2026
    9:  'CLF27.NYM',    # Jan 2027
    11: 'CLH27.NYM',    # Mar 2027
    14: 'CLM27.NYM',    # Jun 2027
    20: 'CLZ27.NYM',    # Dec 2027
}

BRENT_CONTRACTS = {
    2:  'BZM26.NYM',    # Jun 2026
    3:  'BZN26.NYM',    # Jul 2026
    4:  'BZQ26.NYM',    # Aug 2026
    5:  'BZU26.NYM',    # Sep 2026
    8:  'BZZ26.NYM',    # Dec 2026
    11: 'BZH27.NYM',    # Mar 2027
    14: 'BZM27.NYM',    # Jun 2027
    20: 'BZZ27.NYM',    # Dec 2027
}


@dataclass
class OilForwardCurve:
    """Forward curve for a single oil product."""
    product: str                         # "WTI", "Brent", etc.
    observation_date: pd.Timestamp
    spot: float                          # $/barrel
    tenors_months: np.ndarray            # [1, 2, 3, ..., 24]
    forward_prices: np.ndarray           # $/bbl at each tenor
    futures_prices: dict                 # {tenor: observed_price} (sparse)
    contango_backwardation: str
    carry: float                         # Annualized carry
    implied_convenience_yield: float
    roll_yield_monthly: np.ndarray       # Roll yield between adjacent months


@dataclass
class CrackSpread:
    """3:2:1 crack spread data."""
    observation_date: pd.Timestamp
    crude_price: float                   # $/bbl
    gasoline_price: float                # $/gallon
    heating_oil_price: float             # $/gallon
    crack_spread: float                  # $/bbl
    crack_margin_pct: float              # As % of crude price
    history: pd.DataFrame                # Historical crack spread series


# ── Futures Strip Fetching ────────────────────────────────────────────────────

def fetch_futures_curve(
    product: str = "WTI",
    contracts: dict = None,
) -> dict:
    """Fetch real futures prices across the term structure from Yahoo Finance.

    Args:
        product: "WTI" or "Brent"
        contracts: {tenor_months: ticker} mapping. If None, uses default strip.

    Returns:
        {tenor_months: price} dict with actual settlement prices.
    """
    if contracts is None:
        contracts = WTI_CONTRACTS if product == "WTI" else BRENT_CONTRACTS

    print(f"  [fetch] {product} futures strip ({len(contracts)} contracts)...")
    futures_obs = {}
    for tenor, ticker in sorted(contracts.items()):
        try:
            df = yf.download(ticker, period='5d', progress=False)
            if not df.empty:
                price = df['Close'].iloc[-1]
                if hasattr(price, 'item'):
                    price = price.item()
                futures_obs[tenor] = price
                print(f"    M{tenor:2d} {ticker:15s}: ${price:.2f}")
            else:
                print(f"    M{tenor:2d} {ticker:15s}: no data")
        except Exception as e:
            print(f"    M{tenor:2d} {ticker:15s}: FAIL ({e})")

    print(f"  [done] Got {len(futures_obs)}/{len(contracts)} contracts")
    return futures_obs


# ── Spot / History Fetching ──────────────────────────────────────────────────

def _cache_key(tickers: dict, period: str) -> str:
    h = hashlib.md5(f"{sorted(tickers.items())}_{period}".encode()).hexdigest()[:8]
    return f"oil_prices_{h}.parquet"


def fetch_oil_prices(
    tickers: dict = None,
    period: str = HISTORY_PERIOD,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Fetch oil futures price history for all products.

    Returns DataFrame with columns: WTI, Brent, RBOB_Gasoline, Heating_Oil.
    All prices in native units: crude $/bbl, products $/gallon.
    """
    if tickers is None:
        tickers = TICKERS

    cache_file = os.path.join(CACHE_DIR, _cache_key(tickers, period))

    if use_cache and os.path.exists(cache_file):
        df = pd.read_parquet(cache_file)
        age_hours = (pd.Timestamp.now() - pd.Timestamp(
            os.path.getmtime(cache_file), unit="s")).total_seconds() / 3600
        print(f"  [cache] Loaded {len(df)} rows, {list(df.columns)} "
              f"(age: {age_hours:.1f}h)")
        return df

    import yfinance as yf
    print(f"  [fetch] Downloading {list(tickers.keys())} ({period})...")

    frames = {}
    for name, symbol in tickers.items():
        try:
            tk = yf.Ticker(symbol)
            hist = tk.history(period=period)
            if not hist.empty:
                hist.index = pd.to_datetime(hist.index).tz_localize(None)
                frames[name] = hist["Close"]
                print(f"    {name} ({symbol}): {len(hist)} rows, "
                      f"last = ${hist['Close'].iloc[-1]:.2f}")
            else:
                print(f"    WARN: {name} ({symbol}) returned empty")
        except Exception as e:
            print(f"    WARN: {name} ({symbol}) failed: {e}")

    df = pd.DataFrame(frames)
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    df.to_parquet(cache_file)
    print(f"  [cache] Saved {len(df)} rows to {cache_file}")
    return df


def fetch_oil_price_detail(
    symbol: str = "CL=F",
    period: str = HISTORY_PERIOD,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Fetch OHLCV for a single oil futures contract.

    Returns DataFrame with columns: Open, High, Low, Close, Volume.
    """
    cache_file = os.path.join(
        CACHE_DIR, f"oil_detail_{symbol.replace('=', '')}_{period}.parquet")

    if use_cache and os.path.exists(cache_file):
        df = pd.read_parquet(cache_file)
        print(f"  [cache] {symbol}: {len(df)} rows")
        return df

    import yfinance as yf
    print(f"  [fetch] {symbol} OHLCV ({period})...")
    tk = yf.Ticker(symbol)
    df = tk.history(period=period)
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df = df[["Open", "High", "Low", "Close", "Volume"]]
    df.to_parquet(cache_file)
    print(f"  [cache] Saved {len(df)} rows")
    return df


# ── Forward Curve Construction ───────────────────────────────────────────────

def _cost_of_carry_forward(
    spot: float, tenor_months: int, r: float, y: float,
) -> float:
    """F = S * exp((r - y) * T)."""
    T = tenor_months / 12.0
    return spot * np.exp((r - y) * T)


def _infer_convenience_yield(
    spot: float, forward: float, tenor_months: int, r: float,
) -> float:
    """y = r - ln(F/S) / T."""
    T = tenor_months / 12.0
    if T <= 0 or spot <= 0 or forward <= 0:
        return 0.03
    return r - np.log(forward / spot) / T


def build_oil_forward_curve(
    product: str = "WTI",
    spot: float = None,
    observation_date: pd.Timestamp = None,
    futures_obs: dict = None,
    r: float = RISK_FREE_RATE,
    max_tenor: int = MAX_HEDGE_TENOR_MONTHS,
) -> OilForwardCurve:
    """Build a forward curve for an oil product.

    Args:
        product: "WTI" or "Brent"
        spot: Current front-month price ($/bbl)
        futures_obs: Optional {tenor_months: observed_price} for calibration
            e.g., {3: 72.5, 6: 71.0, 12: 69.5} for backwardated WTI
        r: Risk-free rate
        max_tenor: Maximum forward tenor in months

    Returns:
        OilForwardCurve with forward prices at each monthly tenor.
    """
    if observation_date is None:
        observation_date = pd.Timestamp.now().normalize()

    # Default convenience yield by product
    y_default = (CONVENIENCE_YIELD_WTI if product in ("WTI", "CL")
                 else CONVENIENCE_YIELD_BRENT)

    tenors = np.arange(1, max_tenor + 1)

    if futures_obs and len(futures_obs) >= 2:
        # Cubic spline through observed points
        obs_tenors = np.array(sorted(futures_obs.keys()))
        obs_prices = np.array([futures_obs[t] for t in obs_tenors])

        all_tenors = np.concatenate([[0], obs_tenors])
        all_prices = np.concatenate([[spot], obs_prices])

        cs = CubicSpline(all_tenors, all_prices, bc_type="natural")

        forward_prices = np.empty(len(tenors))
        for i, t in enumerate(tenors):
            if t <= obs_tenors.max():
                forward_prices[i] = cs(t)
            else:
                last_t = obs_tenors.max()
                last_p = futures_obs[int(last_t)]
                dt = (t - last_t) / 12.0
                y_impl = _infer_convenience_yield(spot, last_p, last_t, r)
                forward_prices[i] = last_p * np.exp((r - y_impl) * dt)
    else:
        # Pure cost-of-carry
        forward_prices = np.array([
            _cost_of_carry_forward(spot, t, r, y_default)
            for t in tenors
        ])

    # Contango vs backwardation
    near = forward_prices[0]
    far = forward_prices[min(11, len(forward_prices) - 1)]
    structure = "contango" if far > near else "backwardation"

    # Annualized carry
    carry = (far / spot - 1.0) * (12.0 / min(12, len(forward_prices)))

    # Implied convenience yield from 3-month
    y_implied = _infer_convenience_yield(spot, forward_prices[2], 3, r)

    # Roll yield between adjacent months
    roll_yield = np.diff(forward_prices) / forward_prices[:-1] * -1
    roll_yield = np.append(roll_yield, roll_yield[-1])  # pad last

    return OilForwardCurve(
        product=product,
        observation_date=observation_date,
        spot=spot,
        tenors_months=tenors,
        forward_prices=forward_prices,
        futures_prices=futures_obs or {},
        contango_backwardation=structure,
        carry=carry,
        implied_convenience_yield=y_implied,
        roll_yield_monthly=roll_yield,
    )


# ── Crack Spread ─────────────────────────────────────────────────────────────

def compute_crack_spread(prices: pd.DataFrame) -> CrackSpread:
    """Compute 3:2:1 crack spread from price data.

    3:2:1 = (2 * Gasoline_$/bbl + 1 * HeatOil_$/bbl - 3 * Crude_$/bbl) / 3

    Gasoline and heating oil trade in $/gallon, so convert to $/bbl (* 42).
    """
    required = ["WTI", "RBOB_Gasoline", "Heating_Oil"]
    for col in required:
        if col not in prices.columns:
            raise ValueError(f"Missing column: {col}. Need {required}")

    crude = prices["WTI"]
    gasoline_bbl = prices["RBOB_Gasoline"] * GASOLINE_GAL_PER_BBL
    heating_bbl = prices["Heating_Oil"] * HEATING_OIL_GAL_PER_BBL

    crack = (CRACK_RATIO_GASOLINE * gasoline_bbl
             + CRACK_RATIO_HEATING_OIL * heating_bbl
             - CRACK_RATIO_CRUDE * crude) / CRACK_RATIO_CRUDE

    history = pd.DataFrame({
        "WTI": crude,
        "Gasoline_bbl": gasoline_bbl,
        "HeatOil_bbl": heating_bbl,
        "crack_spread": crack,
    }).dropna()

    latest = history.iloc[-1]

    return CrackSpread(
        observation_date=history.index[-1],
        crude_price=latest["WTI"],
        gasoline_price=prices["RBOB_Gasoline"].iloc[-1],
        heating_oil_price=prices["Heating_Oil"].iloc[-1],
        crack_spread=latest["crack_spread"],
        crack_margin_pct=latest["crack_spread"] / latest["WTI"] * 100,
        history=history,
    )


# ── WTI-Brent Spread ────────────────────────────────────────────────────────

def compute_wti_brent_spread(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute WTI-Brent spread ($/bbl).

    Negative = WTI discount (normal; Cushing landlocked vs seaborne Brent).
    Widening discount = US oversupply or pipeline bottleneck.
    Narrowing = US export capacity relief.
    """
    if "WTI" not in prices.columns or "Brent" not in prices.columns:
        raise ValueError("Need both WTI and Brent columns")

    spread = prices["WTI"] - prices["Brent"]
    result = pd.DataFrame({
        "WTI": prices["WTI"],
        "Brent": prices["Brent"],
        "spread": spread,
        "spread_pct": spread / prices["Brent"] * 100,
        "spread_zscore": (spread - spread.rolling(63).mean())
                         / spread.rolling(63).std(),
    }).dropna()

    return result


# ── Convenience Functions ────────────────────────────────────────────────────

def curve_to_dataframe(curve: OilForwardCurve) -> pd.DataFrame:
    """Convert forward curve to display table."""
    return pd.DataFrame({
        "tenor_months": curve.tenors_months,
        "forward_price": curve.forward_prices,
        "premium_to_spot_pct": (curve.forward_prices / curve.spot - 1) * 100,
        "roll_yield_monthly": curve.roll_yield_monthly * 100,
    })


def build_historical_curves(
    price_series: pd.Series,
    product: str = "WTI",
    r: float = RISK_FREE_RATE,
    max_tenor: int = MAX_HEDGE_TENOR_MONTHS,
    resample: str = "ME",
) -> list[OilForwardCurve]:
    """Build monthly forward curves from historical spot prices."""
    monthly = price_series.resample(resample).last().dropna()
    curves = []

    for date, spot in monthly.items():
        curve = build_oil_forward_curve(
            product=product,
            spot=spot,
            observation_date=pd.Timestamp(date),
            r=r,
            max_tenor=max_tenor,
        )
        curves.append(curve)

    print(f"  Built {len(curves)} monthly {product} forward curves "
          f"({monthly.index[0]:%Y-%m} to {monthly.index[-1]:%Y-%m})")
    return curves
