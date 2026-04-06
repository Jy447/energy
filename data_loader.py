"""
Shared data loader for energy macro-causal projects.
Fetches from Yahoo Finance + FRED, caches to parquet.
"""
import os, hashlib, json
import pandas as pd
import numpy as np
import yfinance as yf
from fredapi import Fred
from config import (
    CACHE_DIR, FRED_API_KEY, TICKERS, FRED_SERIES,
    START_DATE, END_DATE,
)

def _cache_path(name: str, params: dict) -> str:
    h = hashlib.md5(json.dumps(params, sort_keys=True).encode()).hexdigest()[:8]
    return os.path.join(CACHE_DIR, f"{name}_{h}.parquet")


def load_yahoo(tickers: dict = None, start=START_DATE, end=END_DATE,
               force=False) -> pd.DataFrame:
    """Fetch adjusted close from Yahoo Finance, cache to parquet."""
    tickers = tickers or TICKERS
    cp = _cache_path("yahoo", {"t": list(tickers.values()), "s": start, "e": end})
    if os.path.exists(cp) and not force:
        print(f"  [cache] {cp}")
        return pd.read_parquet(cp)

    print(f"  [download] Yahoo Finance: {len(tickers)} tickers ...")
    frames = {}
    for name, sym in tickers.items():
        try:
            df = yf.download(sym, start=start, end=end, progress=False, auto_adjust=True)
            if df.empty:
                print(f"    WARN: {name} ({sym}) returned empty")
                continue
            # Handle MultiIndex columns from yfinance
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            frames[name] = df["Close"]
        except Exception as e:
            print(f"    WARN: {name} ({sym}) failed: {e}")
    out = pd.DataFrame(frames)
    out.index = pd.to_datetime(out.index)
    out.to_parquet(cp)
    print(f"  [saved] {cp}  shape={out.shape}")
    return out


def load_fred(series: dict = None, start=START_DATE, end=END_DATE,
              force=False) -> pd.DataFrame:
    """Fetch FRED series, forward-fill monthly/weekly to daily, cache."""
    series = series or FRED_SERIES
    cp = _cache_path("fred", {"s": list(series.keys()), "start": start, "end": end})
    if os.path.exists(cp) and not force:
        print(f"  [cache] {cp}")
        return pd.read_parquet(cp)

    print(f"  [download] FRED: {len(series)} series ...")
    fred = Fred(api_key=FRED_API_KEY)
    frames = {}
    for sid, label in series.items():
        try:
            s = fred.get_series(sid, observation_start=start, observation_end=end)
            if s is not None and len(s) > 0:
                frames[sid] = s
            else:
                print(f"    WARN: {sid} ({label}) returned empty")
        except Exception as e:
            print(f"    WARN: {sid} ({label}) failed: {e}")
    out = pd.DataFrame(frames)
    out.index = pd.to_datetime(out.index)
    # Reindex to business days with forward-fill
    bdays = pd.bdate_range(start=out.index.min(), end=out.index.max())
    out = out.reindex(bdays).ffill()
    out.to_parquet(cp)
    print(f"  [saved] {cp}  shape={out.shape}")
    return out


def load_all(force=False) -> pd.DataFrame:
    """Load Yahoo + FRED data, merge on date, return combined DataFrame."""
    yahoo = load_yahoo(force=force)
    fred = load_fred(force=force)

    # Align on common dates
    combined = yahoo.join(fred, how="outer").sort_index()
    combined = combined.ffill().dropna(how="all")
    print(f"  [combined] shape={combined.shape}, "
          f"range={combined.index[0].date()} to {combined.index[-1].date()}")
    return combined


def compute_returns(df: pd.DataFrame, periods=(1, 5, 20, 60)) -> dict:
    """Compute log returns at multiple horizons."""
    rets = {}
    for p in periods:
        rets[f"ret_{p}d"] = np.log(df / df.shift(p))
    return rets


if __name__ == "__main__":
    data = load_all(force=False)
    print("\nColumns:")
    for c in sorted(data.columns):
        print(f"  {c}")
    print(f"\nShape: {data.shape}")
    print(f"Date range: {data.index[0].date()} — {data.index[-1].date()}")
    print(f"Non-null counts:\n{data.count().sort_values()}")
