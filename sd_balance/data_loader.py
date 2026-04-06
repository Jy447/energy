"""
Data Loader — Merge all sources into a unified monthly DataFrame.

Handles frequency alignment (quarterly -> monthly interpolation),
unit conversions, and missing data filling.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

from config import CACHE_DIR, HISTORY_START


LBS_PER_MT = 2204.62


@dataclass
class BalanceSheetData:
    """Unified dataset for S/D balance sheet analysis."""
    df: pd.DataFrame                    # Monthly panel with all merged data
    copper_price_mt: pd.Series          # Monthly copper price ($/tonne)
    copper_price_lb: pd.Series          # Monthly copper price ($/lb)
    mine_production_kt: pd.Series       # Monthly mine production (kt)
    refined_production_kt: pd.Series    # Monthly refined production (kt)
    demand_kt: pd.Series                # Monthly demand (kt)
    lme_stocks_kt: pd.Series            # LME warehouse stocks (kt)
    shfe_stocks_kt: pd.Series           # SHFE inventory (kt)
    total_visible_stocks_kt: pd.Series  # Sum of exchange inventories (kt)
    china_net_imports_kt: pd.Series     # Monthly China net imports (kt)
    fred_macro: pd.DataFrame            # FRED macro indicators
    tcrc: pd.DataFrame                  # Annual TC/RC benchmark


def _interpolate_quarterly_to_monthly(
    quarterly_df: pd.DataFrame,
    target_index: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Interpolate quarterly data to monthly using cubic spline.

    This preserves quarterly totals better than linear interpolation.
    Each quarterly value is divided by 3 for monthly rate.
    """
    result = pd.DataFrame(index=target_index)

    for col in quarterly_df.columns:
        q_vals = quarterly_df[col].dropna()
        if len(q_vals) < 2:
            result[col] = np.nan
            continue

        # Monthly rate = quarterly / 3
        monthly_rate = q_vals / 3.0

        # Cubic spline interpolation
        q_numeric = (q_vals.index - q_vals.index[0]).days.astype(float)
        t_numeric = (target_index - q_vals.index[0]).days.astype(float)

        # Only interpolate within range
        mask = (t_numeric >= q_numeric.min()) & (t_numeric <= q_numeric.max())
        cs = CubicSpline(q_numeric, monthly_rate.values, bc_type="natural")
        interp = pd.Series(np.nan, index=target_index)
        interp[mask] = cs(t_numeric[mask])

        # Extrapolate last quarter with flat extension
        last_val = monthly_rate.iloc[-1]
        interp[t_numeric > q_numeric.max()] = last_val

        result[col] = interp

    return result


def _resample_daily_to_monthly(
    daily_df: pd.DataFrame,
    method: str = "last",
) -> pd.DataFrame:
    """Resample daily data to monthly.

    method: 'last' for stocks/levels, 'mean' for prices, 'sum' for flows.
    """
    if method == "last":
        return daily_df.resample("ME").last()
    elif method == "mean":
        return daily_df.resample("ME").mean()
    elif method == "sum":
        return daily_df.resample("ME").sum()
    return daily_df.resample("ME").last()


def merge_all_sources(raw_data: dict) -> BalanceSheetData:
    """Merge all raw sources into a unified monthly BalanceSheetData."""

    # Define common monthly index
    start = pd.Timestamp(HISTORY_START)
    end = pd.Timestamp.now().normalize()
    monthly_idx = pd.date_range(start, end, freq="MS")

    print(f"\n-- Merging Data ({start:%Y-%m} to {end:%Y-%m}) --\n")

    # 1. Copper price (daily -> monthly mean)
    copper_price_lb = pd.Series(np.nan, index=monthly_idx, name="copper_price_lb")
    if "copper_price" in raw_data and not raw_data["copper_price"].empty:
        cp = raw_data["copper_price"]["Close"]
        monthly_price = cp.resample("MS").mean()
        copper_price_lb = monthly_price.reindex(monthly_idx, method="ffill")
        print(f"  Copper price: {copper_price_lb.dropna().shape[0]} months")

    copper_price_mt = copper_price_lb * LBS_PER_MT

    # 2. Mine production (quarterly -> monthly)
    mine_prod = pd.Series(np.nan, index=monthly_idx, name="mine_production_kt")
    if "mine_production" in raw_data:
        interp = _interpolate_quarterly_to_monthly(
            raw_data["mine_production"], monthly_idx,
        )
        if "mine_production_kt" in interp.columns:
            mine_prod = interp["mine_production_kt"]
            print(f"  Mine production: {mine_prod.dropna().shape[0]} months (interpolated)")

    # 3. Refined production (quarterly -> monthly)
    refined_prod = pd.Series(np.nan, index=monthly_idx, name="refined_production_kt")
    if "refined_production" in raw_data:
        interp = _interpolate_quarterly_to_monthly(
            raw_data["refined_production"], monthly_idx,
        )
        if "refined_production_kt" in interp.columns:
            refined_prod = interp["refined_production_kt"]
            print(f"  Refined production: {refined_prod.dropna().shape[0]} months")

    # 4. Demand (quarterly -> monthly)
    demand = pd.Series(np.nan, index=monthly_idx, name="demand_kt")
    if "demand" in raw_data:
        interp = _interpolate_quarterly_to_monthly(
            raw_data["demand"], monthly_idx,
        )
        if "demand_kt" in interp.columns:
            demand = interp["demand_kt"]
            print(f"  Demand: {demand.dropna().shape[0]} months")

    # 5. Exchange inventories (already monthly)
    lme_stocks = pd.Series(np.nan, index=monthly_idx, name="lme_stocks_kt")
    shfe_stocks = pd.Series(np.nan, index=monthly_idx, name="shfe_stocks_kt")
    total_stocks = pd.Series(np.nan, index=monthly_idx, name="total_visible_stocks_kt")
    if "inventories" in raw_data:
        inv = raw_data["inventories"].reindex(monthly_idx, method="ffill")
        lme_stocks = inv.get("lme_stocks_kt", lme_stocks)
        shfe_stocks = inv.get("shfe_stocks_kt", shfe_stocks)
        total_stocks = inv.get("total_visible_stocks_kt", total_stocks)
        print(f"  Inventories: {total_stocks.dropna().shape[0]} months")

    # 6. China trade (already monthly)
    china_net = pd.Series(np.nan, index=monthly_idx, name="china_net_imports_kt")
    if "china_trade" in raw_data:
        ct = raw_data["china_trade"].reindex(monthly_idx, method="ffill")
        china_net = ct.get("china_net_imports_kt", china_net)
        print(f"  China trade: {china_net.dropna().shape[0]} months")

    # 7. FRED macro
    fred = pd.DataFrame(index=monthly_idx)
    if "fred" in raw_data and not raw_data["fred"].empty:
        fred_raw = raw_data["fred"]
        fred_raw.index = pd.to_datetime(fred_raw.index)
        fred = fred_raw.resample("MS").last().reindex(monthly_idx, method="ffill")
        print(f"  FRED macro: {fred.dropna(how='all').shape[0]} months, "
              f"{len(fred.columns)} series")

    # 8. TC/RC
    tcrc = raw_data.get("tcrc", pd.DataFrame())

    # Build unified DataFrame
    df = pd.DataFrame({
        "copper_price_lb": copper_price_lb,
        "copper_price_mt": copper_price_mt,
        "mine_production_kt": mine_prod,
        "refined_production_kt": refined_prod,
        "demand_kt": demand,
        "lme_stocks_kt": lme_stocks,
        "shfe_stocks_kt": shfe_stocks,
        "total_visible_stocks_kt": total_stocks,
        "china_net_imports_kt": china_net,
    }, index=monthly_idx)

    # Add FRED columns
    for col in fred.columns:
        df[f"fred_{col}"] = fred[col]

    print(f"\n  Merged DataFrame: {df.shape[0]} months x {df.shape[1]} columns")

    return BalanceSheetData(
        df=df,
        copper_price_mt=copper_price_mt,
        copper_price_lb=copper_price_lb,
        mine_production_kt=mine_prod,
        refined_production_kt=refined_prod,
        demand_kt=demand,
        lme_stocks_kt=lme_stocks,
        shfe_stocks_kt=shfe_stocks,
        total_visible_stocks_kt=total_stocks,
        china_net_imports_kt=china_net,
        fred_macro=fred,
        tcrc=tcrc,
    )


def load_data(use_cache: bool = True) -> BalanceSheetData:
    """Main entry point: fetch all sources and merge."""
    from scraper import fetch_all_sources
    raw = fetch_all_sources(use_cache=use_cache)
    return merge_all_sources(raw)
