"""
Copper S/D Balance Sheet

Monthly balance = total refined supply - total demand
Positive balance = surplus (inventory should build)
Negative balance = deficit (inventory should draw)

Key validation: balance should correlate with visible inventory changes.
The gap = "hidden stocks" (unreported inventory, bonded warehouses, etc.)
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from config import GLOBAL_DEMAND_KT, DEMAND_SECTORS, DEMAND_PROXIES
from data_loader import BalanceSheetData
from industry_chain import IndustryChainState


@dataclass
class BalanceSheet:
    """Monthly S/D balance sheet."""
    monthly_df: pd.DataFrame            # Full balance sheet table
    supply_total_kt: pd.Series          # kt/month
    demand_total_kt: pd.Series          # kt/month
    demand_by_sector: pd.DataFrame      # Columns per sector
    balance_kt: pd.Series               # surplus (+) / deficit (-)
    cumulative_balance_kt: pd.Series    # Running cumulative
    actual_stock_change_kt: pd.Series   # Actual inventory change
    tracking_error_kt: pd.Series        # balance - actual stock change
    balance_price_corr: float           # Correlation: balance vs price change


def compute_demand_by_sector(
    data: BalanceSheetData,
    base_demand_monthly_kt: float = GLOBAL_DEMAND_KT / 12,
    sector_weights: dict = None,
    proxy_config: dict = None,
) -> pd.DataFrame:
    """Compute demand per sector using macro proxies.

    Each sector: demand_i = base * weight_i * (1 + proxy_growth_yoy * elasticity)
    """
    if sector_weights is None:
        sector_weights = DEMAND_SECTORS
    if proxy_config is None:
        proxy_config = DEMAND_PROXIES

    index = data.df.index
    demand = pd.DataFrame(index=index)

    for sector, weight in sector_weights.items():
        base = base_demand_monthly_kt * weight

        if sector in proxy_config and data.fred_macro is not None:
            cfg = proxy_config[sector]
            fred_col = cfg.get("fred_series", "")
            elasticity = cfg.get("elasticity", 1.0)

            # Look for matching FRED column
            matching_col = None
            for col in data.fred_macro.columns:
                if fred_col.lower() in col.lower():
                    matching_col = col
                    break

            if matching_col is not None:
                proxy = data.fred_macro[matching_col].reindex(index, method="ffill")
                yoy_growth = proxy.pct_change(12)  # YoY growth rate
                growth_factor = 1.0 + yoy_growth.fillna(0) * elasticity
                demand[sector] = base * growth_factor.clip(0.7, 1.5)
                continue

        # Fallback: constant demand with slight upward trend
        trend = np.linspace(0.95, 1.05, len(index))
        demand[sector] = base * trend

    return demand


def compute_balance(
    chain: IndustryChainState,
    demand_by_sector: pd.DataFrame,
    data: BalanceSheetData,
) -> BalanceSheet:
    """Compute monthly S/D balance and validate against inventories."""

    supply = chain.total_refined_supply_kt
    demand = demand_by_sector.sum(axis=1)

    # Balance = supply - demand
    balance = supply - demand

    # Cumulative balance
    cum_balance = balance.cumsum()

    # Actual stock change from exchange inventories
    stock_change = data.total_visible_stocks_kt.diff()

    # Tracking error = balance - actual stock change
    # This reveals hidden/unreported inventory
    tracking_error = balance - stock_change.reindex(balance.index, fill_value=0)

    # Correlation: cumulative balance vs copper price
    # Negative correlation expected: surplus -> lower prices
    price_valid = data.copper_price_mt.dropna()
    balance_valid = cum_balance.reindex(price_valid.index).dropna()
    common = price_valid.index.intersection(balance_valid.index)

    if len(common) > 12:
        corr, _ = stats.pearsonr(
            balance_valid.loc[common],
            price_valid.loc[common],
        )
    else:
        corr = np.nan

    # Build monthly table
    monthly_df = pd.DataFrame({
        # Supply side
        "mine_supply_kt": chain.mine_supply_kt,
        "concentrate_kt": chain.concentrate_supply_kt,
        "sxew_kt": chain.sxew_production_kt,
        "smelter_output_kt": chain.smelter_output_kt,
        "scrap_kt": chain.scrap_supply_kt,
        "total_supply_kt": supply,
        # Demand side
        **{f"demand_{s}_kt": demand_by_sector[s] for s in demand_by_sector.columns},
        "total_demand_kt": demand,
        # Balance
        "balance_kt": balance,
        "cumulative_balance_kt": cum_balance,
        # Inventories
        "visible_stocks_kt": data.total_visible_stocks_kt,
        "stock_change_kt": stock_change,
        "tracking_error_kt": tracking_error,
        # Market
        "copper_price_mt": data.copper_price_mt,
        "smelter_utilization": chain.smelter_utilization,
        "tcrc": chain.tcrc_indicator,
    })

    print("\n-- Balance Sheet Summary --\n")
    recent = monthly_df.tail(12).dropna()
    if not recent.empty:
        print(f"  Last 12 months avg:")
        print(f"    Supply:  {recent['total_supply_kt'].mean():.0f} kt/month "
              f"({recent['total_supply_kt'].mean() * 12:.0f} kt/year)")
        print(f"    Demand:  {recent['total_demand_kt'].mean():.0f} kt/month "
              f"({recent['total_demand_kt'].mean() * 12:.0f} kt/year)")
        avg_bal = recent['balance_kt'].mean()
        status = "SURPLUS" if avg_bal > 0 else "DEFICIT"
        print(f"    Balance: {avg_bal:+.0f} kt/month ({status})")
        print(f"    Visible stocks: {recent['visible_stocks_kt'].mean():.0f} kt")
        print(f"    Smelter util:   {recent['smelter_utilization'].mean():.1%}")

    print(f"\n  Balance-Price correlation: {corr:.3f} "
          f"({'expected negative' if corr < 0 else 'unexpected positive'})")

    return BalanceSheet(
        monthly_df=monthly_df,
        supply_total_kt=supply,
        demand_total_kt=demand,
        demand_by_sector=demand_by_sector,
        balance_kt=balance,
        cumulative_balance_kt=cum_balance,
        actual_stock_change_kt=stock_change,
        tracking_error_kt=tracking_error,
        balance_price_corr=corr,
    )


def format_balance_table(bs: BalanceSheet, year: int = None) -> pd.DataFrame:
    """Pretty-format annual balance sheet matching industry convention.

    Rows: Supply items, Demand items, Balance, Stocks.
    Columns: Years or quarters.
    """
    df = bs.monthly_df.copy()

    if year is not None:
        df = df[df.index.year == year]

    # Annualize to kt/year
    annual = df.resample("YE").sum()
    # Stocks and utilization should be averaged, not summed
    annual["visible_stocks_kt"] = df["visible_stocks_kt"].resample("YE").mean()
    annual["smelter_utilization"] = df["smelter_utilization"].resample("YE").mean()
    annual["copper_price_mt"] = df["copper_price_mt"].resample("YE").mean()
    annual["tcrc"] = df["tcrc"].resample("YE").mean()

    display = annual[[
        "mine_supply_kt", "concentrate_kt", "sxew_kt",
        "smelter_output_kt", "scrap_kt", "total_supply_kt",
        "total_demand_kt", "balance_kt",
        "visible_stocks_kt", "copper_price_mt", "tcrc",
    ]].T

    display.index = [
        "Mine Supply", "Concentrate", "SX-EW",
        "Smelter Output", "Scrap", "Total Supply",
        "Total Demand", "Balance (S-D)",
        "Visible Stocks (avg)", "Cu Price ($/t avg)", "TC ($/t avg)",
    ]

    return display
