"""
Volatility Analysis for Commodity Options

1. Historical Vol Cone — realized vol at multiple windows + percentile bands
2. Implied Vol Surface — synthetic surface from Black-76 + skew model
3. Term Structure of Vol — how vol varies with expiry
4. Skew Analysis — put skew / call skew (commodity-specific: often negative skew)
5. Vol-of-Vol — volatility clustering, GARCH-like analysis
"""
import os
import hashlib

import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.optimize import brentq

from config import (
    CACHE_DIR, YAHOO_COPPER_TICKER, RISK_FREE_RATE, LBS_PER_MT,
    VOL_WINDOWS, VOL_CONE_PERCENTILES,
    MONEYNESS_RANGE, EXPIRY_MONTHS,
)


def fetch_copper_data(ticker=YAHOO_COPPER_TICKER, period="5y"):
    """Fetch copper futures data via yfinance."""
    cache = os.path.join(CACHE_DIR, f"oa_copper_{period}.parquet")
    if os.path.exists(cache):
        df = pd.read_parquet(cache)
        print(f"  [cache] {len(df)} rows")
        return df
    import yfinance as yf
    df = yf.Ticker(ticker).history(period=period)
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df = df[["Open", "High", "Low", "Close", "Volume"]]
    df.to_parquet(cache)
    print(f"  [fetch] {len(df)} rows")
    return df


# ── Historical Volatility Cone ──────────────────────────────────────────────

def compute_realized_vol(
    prices: pd.Series,
    windows: list = None,
) -> pd.DataFrame:
    """Compute annualized realized volatility for multiple windows."""
    if windows is None:
        windows = VOL_WINDOWS

    log_ret = np.log(prices / prices.shift(1)).dropna()
    result = pd.DataFrame(index=log_ret.index)

    for w in windows:
        result[f"rvol_{w}d"] = log_ret.rolling(w).std() * np.sqrt(252)

    return result


def compute_vol_cone(
    prices: pd.Series,
    windows: list = None,
    percentiles: list = None,
) -> pd.DataFrame:
    """Volatility cone: percentile bands of realized vol across windows.

    Shows where current vol sits relative to historical range.
    """
    if windows is None:
        windows = VOL_WINDOWS
    if percentiles is None:
        percentiles = VOL_CONE_PERCENTILES

    rvol = compute_realized_vol(prices, windows)
    rows = []

    for w in windows:
        col = f"rvol_{w}d"
        data = rvol[col].dropna()
        row = {"window_days": w, "current": data.iloc[-1]}
        for p in percentiles:
            row[f"p{p}"] = np.percentile(data, p)
        rows.append(row)

    return pd.DataFrame(rows).set_index("window_days")


# ── Real Options Data (yfinance) ─────────────────────────────────────────────

def fetch_real_option_chain(
    ticker: str = YAHOO_COPPER_TICKER,
) -> dict:
    """Fetch real option chains from yfinance.

    Returns dict of {expiry_date: (calls_df, puts_df)}.
    Data may be sparse for commodity futures — falls back to synthetic if empty.
    """
    import yfinance as yf
    tk = yf.Ticker(ticker)

    try:
        expirations = tk.options
    except Exception as e:
        print(f"  [WARN] No options data for {ticker}: {e}")
        return {}

    if not expirations:
        print(f"  [INFO] No option expirations available for {ticker}")
        return {}

    print(f"  [options] {len(expirations)} expiries available for {ticker}")
    chains = {}

    for exp in expirations[:6]:  # First 6 expiries to avoid rate limiting
        try:
            chain = tk.option_chain(exp)
            calls = chain.calls
            puts = chain.puts

            # Filter for reasonable data: non-zero volume or open interest
            calls_good = calls[(calls["volume"] > 0) | (calls["openInterest"] > 0)]
            puts_good = puts[(puts["volume"] > 0) | (puts["openInterest"] > 0)]

            if len(calls_good) > 0 or len(puts_good) > 0:
                chains[exp] = {"calls": calls_good, "puts": puts_good}
                print(f"    {exp}: {len(calls_good)} calls, {len(puts_good)} puts "
                      f"with activity")
            else:
                print(f"    {exp}: no liquid strikes (skipping)")
        except Exception as e:
            print(f"    {exp}: fetch failed ({e})")

    return chains


def extract_real_vol_surface(
    chains: dict,
    spot: float,
    r: float = RISK_FREE_RATE,
) -> pd.DataFrame:
    """Extract implied vol from real option chains.

    Uses the impliedVolatility column from yfinance (pre-computed),
    or computes it from mid prices using Black-76.
    """
    rows = []
    today = pd.Timestamp.now().normalize()

    for exp_str, data in chains.items():
        exp_date = pd.Timestamp(exp_str)
        T = max((exp_date - today).days / 365.0, 1 / 365)
        F = spot * np.exp(r * T)

        for opt_type, df in [("call", data["calls"]), ("put", data["puts"])]:
            for _, row in df.iterrows():
                strike = row["strike"]
                iv = row.get("impliedVolatility", np.nan)
                mid = (row.get("bid", 0) + row.get("ask", 0)) / 2
                volume = row.get("volume", 0)
                oi = row.get("openInterest", 0)

                if pd.isna(iv) or iv <= 0:
                    # Try to compute from mid price
                    if mid > 0 and T > 0:
                        try:
                            iv = _implied_vol_from_price(mid, F, strike, T, r, opt_type)
                        except Exception:
                            continue
                    else:
                        continue

                moneyness = strike / F if F > 0 else np.nan

                rows.append({
                    "expiry": exp_str,
                    "expiry_months": max(1, round(T * 12)),
                    "T_years": T,
                    "strike": strike,
                    "forward": F,
                    "moneyness": moneyness,
                    "implied_vol": iv,
                    "mid_price": mid,
                    "volume": volume,
                    "open_interest": oi,
                    "option_type": opt_type,
                    "source": "market",
                })

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    print(f"  [vol surface] {len(df)} data points from market")
    return df


def _implied_vol_from_price(price, F, K, T, r, opt_type):
    """Compute implied vol from option price using Brent's method."""
    def objective(sigma):
        return _black76_price(F, K, T, r, sigma, opt_type) - price
    return brentq(objective, 0.01, 3.0, xtol=1e-6)


# ── Implied Volatility Surface (Synthetic) ──────────────────────────────────

def _black76_price(F, K, T, r, sigma, opt_type="call"):
    if T <= 0:
        return max(F - K, 0) if opt_type == "call" else max(K - F, 0)
    d1 = (np.log(F / K) + 0.5 * sigma**2 * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    df = np.exp(-r * T)
    if opt_type == "call":
        return df * (F * norm.cdf(d1) - K * norm.cdf(d2))
    return df * (K * norm.cdf(-d2) - F * norm.cdf(-d1))


def build_synthetic_vol_surface(
    spot: float,
    base_vol: float,
    moneyness_grid: list = None,
    expiry_months: list = None,
    r: float = RISK_FREE_RATE,
) -> pd.DataFrame:
    """Build a synthetic implied vol surface using a skew model.

    Commodity vol surface characteristics:
    - Typically shows NEGATIVE skew (puts more expensive than calls)
    - This reflects downside risk from demand shocks, inventory builds
    - Vol term structure: usually upward-sloping in normal markets
      (contango in vol), inverted during crises

    Skew model: sigma(K, T) = base_vol * (1 + skew * (1 - K/F) + smile * (1 - K/F)^2)
    Term structure: base_vol * (1 + term_slope * sqrt(T))
    """
    if moneyness_grid is None:
        moneyness_grid = MONEYNESS_RANGE
    if expiry_months is None:
        expiry_months = EXPIRY_MONTHS

    # Skew parameters (calibrated to typical copper options)
    skew = 0.15          # Negative skew: OTM puts have higher vol
    smile = 0.10         # Slight smile at wings
    term_slope = 0.05    # Upward sloping term structure

    rows = []
    for T_months in expiry_months:
        T = T_months / 12.0
        F = spot * np.exp(r * T)  # Forward price
        term_adj = 1 + term_slope * np.sqrt(T)

        for m in moneyness_grid:
            K = F * m
            log_m = 1 - m  # Distance from ATM
            iv = base_vol * term_adj * (1 + skew * log_m + smile * log_m**2)
            iv = max(iv, 0.05)  # Floor at 5%

            call_price = _black76_price(F, K, T, r, iv, "call")
            put_price = _black76_price(F, K, T, r, iv, "put")

            rows.append({
                "expiry_months": T_months,
                "T_years": T,
                "moneyness": m,
                "strike": K,
                "forward": F,
                "implied_vol": iv,
                "call_price": call_price,
                "put_price": put_price,
            })

    return pd.DataFrame(rows)


# ── Greeks Computation ──────────────────────────────────────────────────────

def compute_greeks_surface(
    spot: float,
    strike: float,
    T: float,
    vol: float,
    r: float = RISK_FREE_RATE,
    spot_range_pct: float = 0.30,
    n_points: int = 100,
) -> pd.DataFrame:
    """Compute Greeks across a range of spot prices for a single option."""
    spots = np.linspace(spot * (1 - spot_range_pct), spot * (1 + spot_range_pct), n_points)
    rows = []

    for s in spots:
        F = s * np.exp(r * T)
        if T <= 0 or vol <= 0:
            continue
        d1 = (np.log(F / strike) + 0.5 * vol**2 * T) / (vol * np.sqrt(T))
        d2 = d1 - vol * np.sqrt(T)
        df = np.exp(-r * T)

        delta_c = df * norm.cdf(d1)
        delta_p = df * (norm.cdf(d1) - 1)
        gamma = df * norm.pdf(d1) / (F * vol * np.sqrt(T))
        vega = df * F * norm.pdf(d1) * np.sqrt(T) / 100
        theta_c = (-df * F * norm.pdf(d1) * vol / (2 * np.sqrt(T))
                    + r * df * (F * norm.cdf(d1) - strike * norm.cdf(d2))) / 365

        rows.append({
            "spot": s,
            "delta_call": delta_c,
            "delta_put": delta_p,
            "gamma": gamma,
            "vega": vega,
            "theta_call": theta_c,
        })

    return pd.DataFrame(rows)


# ── Skew Analysis ───────────────────────────────────────────────────────────

def compute_skew_metrics(vol_surface: pd.DataFrame) -> pd.DataFrame:
    """Compute skew metrics per expiry.

    Risk Reversal = IV(25d call) - IV(25d put) [negative = put skew]
    Butterfly = 0.5*(IV(25d call) + IV(25d put)) - IV(ATM)
    """
    rows = []
    for T in vol_surface["expiry_months"].unique():
        subset = vol_surface[vol_surface["expiry_months"] == T]

        # ATM vol
        atm = subset.loc[(subset["moneyness"] - 1.0).abs().idxmin(), "implied_vol"]

        # 25-delta approximation: ~0.90 moneyness for put, ~1.10 for call
        otm_put = subset.loc[(subset["moneyness"] - 0.90).abs().idxmin(), "implied_vol"]
        otm_call = subset.loc[(subset["moneyness"] - 1.10).abs().idxmin(), "implied_vol"]

        risk_reversal = otm_call - otm_put
        butterfly = 0.5 * (otm_call + otm_put) - atm

        rows.append({
            "expiry_months": T,
            "atm_vol": atm,
            "otm_put_vol": otm_put,
            "otm_call_vol": otm_call,
            "risk_reversal": risk_reversal,
            "butterfly": butterfly,
            "skew_direction": "put" if risk_reversal < 0 else "call",
        })

    return pd.DataFrame(rows)
