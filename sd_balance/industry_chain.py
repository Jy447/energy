"""
Copper Industry Chain Model

Models the physical flow:
  Mine ore -> Concentrator -> Concentrate -> Smelter -> Refined copper
                                                    \-> SX-EW (direct)
                                          Scrap ->/

Key concepts:
- Mine production = ore * grade * recovery rate
- Concentrate = mine output * (1 - SX-EW share)
- Smelter constrained by BOTH capacity and concentrate availability
- TC/RC indicates concentrate market tightness:
    High TC/RC = ample concentrate (good for smelters)
    Low TC/RC = tight (smelters compete for feed)
- Scrap is price-elastic: higher prices bring more recycling
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import (
    MINE_RECOVERY_RATE, SX_EW_SHARE, SMELTER_RECOVERY_RATE,
    TOTAL_SMELTER_CAPACITY, BASE_UTILIZATION,
    SCRAP_BASE_KT, SCRAP_PRICE_ELASTICITY,
    DISRUPTION_ALLOWANCE, GLOBAL_MINE_PRODUCTION_KT,
    TCRC_BENCHMARK,
)
from data_loader import BalanceSheetData


@dataclass
class IndustryChainState:
    """Full state of the copper industry chain (monthly, kt)."""
    mine_supply_kt: pd.Series           # Total mine production
    concentrate_supply_kt: pd.Series    # Concentrate for smelters
    sxew_production_kt: pd.Series       # SX-EW refined output (bypasses smelters)
    smelter_input_kt: pd.Series         # Concentrate consumed by smelters
    smelter_output_kt: pd.Series        # Refined copper from smelters
    scrap_supply_kt: pd.Series          # Secondary (scrap) refined supply
    total_refined_supply_kt: pd.Series  # Smelter + SX-EW + scrap
    smelter_utilization: pd.Series      # Utilization rate
    tcrc_indicator: pd.Series           # TC/RC as tightness signal (annualized)


def compute_mine_supply(
    mine_production_kt: pd.Series,
    disruption_adj: float = 1.0 - DISRUPTION_ALLOWANCE,
) -> pd.Series:
    """Adjusted mine supply = raw production * disruption adjustment.

    The disruption allowance accounts for strikes, weather, accidents, etc.
    Industry standard is ~5% average annual disruption.
    """
    return mine_production_kt * disruption_adj


def compute_concentrate_supply(
    mine_supply_kt: pd.Series,
    sxew_share: float = SX_EW_SHARE,
) -> tuple[pd.Series, pd.Series]:
    """Split mine supply into concentrate (for smelters) and SX-EW (direct).

    SX-EW (Solvent Extraction / Electrowinning) produces cathode copper
    directly from oxide ores without smelting. ~18% of global production.

    Returns: (concentrate_kt, sxew_kt)
    """
    sxew = mine_supply_kt * sxew_share
    concentrate = mine_supply_kt * (1 - sxew_share)
    return concentrate, sxew


def compute_smelter_output(
    concentrate_kt: pd.Series,
    copper_price: pd.Series = None,
    smelter_capacity_monthly_kt: float = TOTAL_SMELTER_CAPACITY / 12,
    base_utilization: float = BASE_UTILIZATION,
    smelter_recovery: float = SMELTER_RECOVERY_RATE,
) -> tuple[pd.Series, pd.Series]:
    """Smelter output is constrained by both capacity and concentrate availability.

    Utilization is modulated by profitability:
    - High copper price = more incentive to run at capacity
    - Low TC/RC = tight concentrate = smelters may cut production

    Returns: (smelter_output_kt, utilization_rate)
    """
    # Base utilization modulated by price signal
    utilization = pd.Series(base_utilization, index=concentrate_kt.index)
    if copper_price is not None and not copper_price.empty:
        price_aligned = copper_price.reindex(concentrate_kt.index, method="ffill")
        price_z = (price_aligned - price_aligned.rolling(24).mean()) / \
                  (price_aligned.rolling(24).std() + 1e-10)
        # Higher price -> higher utilization (capped at 0.95)
        utilization = (base_utilization + 0.03 * price_z).clip(0.65, 0.95)

    # Smelter input = min(concentrate available, capacity * utilization)
    max_input = smelter_capacity_monthly_kt * utilization
    smelter_input = pd.concat([concentrate_kt, max_input], axis=1).min(axis=1)

    # Output = input * recovery rate
    smelter_output = smelter_input * smelter_recovery

    return smelter_output, utilization


def compute_scrap_supply(
    copper_price: pd.Series,
    base_scrap_monthly_kt: float = SCRAP_BASE_KT / 12,
    elasticity: float = SCRAP_PRICE_ELASTICITY,
) -> pd.Series:
    """Scrap supply is price-elastic: higher prices bring more recycling.

    Model: scrap = base * (price / avg_price) ^ elasticity
    """
    if copper_price is None or copper_price.empty:
        return pd.Series(base_scrap_monthly_kt, index=copper_price.index)

    avg_price = copper_price.expanding().mean()
    price_ratio = (copper_price / avg_price).clip(0.5, 2.0)
    scrap = base_scrap_monthly_kt * (price_ratio ** elasticity)
    return scrap


def _build_tcrc_monthly(index: pd.DatetimeIndex) -> pd.Series:
    """Interpolate annual TC/RC to monthly."""
    years = sorted(TCRC_BENCHMARK.keys())
    tc_vals = [TCRC_BENCHMARK[y]["TC"] for y in years]
    dates = [pd.Timestamp(f"{y}-07-01") for y in years]

    tc_series = pd.Series(tc_vals, index=dates)
    tc_monthly = tc_series.reindex(index).interpolate(method="time")
    tc_monthly = tc_monthly.ffill().bfill()
    return tc_monthly


def build_industry_chain(data: BalanceSheetData) -> IndustryChainState:
    """Main entry: compute full copper industry chain from loaded data.

    Flow:
    1. Mine supply (with disruption adjustment)
    2. Split: concentrate + SX-EW
    3. Smelter output (capacity + utilization constrained)
    4. Scrap supply (price-elastic)
    5. Total refined = smelter + SX-EW + scrap
    """
    index = data.df.index

    print("\n-- Building Industry Chain --\n")

    # 1. Mine supply
    mine_supply = compute_mine_supply(data.mine_production_kt)
    print(f"  Mine supply: avg {mine_supply.dropna().mean():.0f} kt/month "
          f"({mine_supply.dropna().mean() * 12:.0f} kt/year)")

    # 2. Concentrate + SX-EW
    concentrate, sxew = compute_concentrate_supply(mine_supply)
    print(f"  Concentrate: avg {concentrate.dropna().mean():.0f} kt/month")
    print(f"  SX-EW: avg {sxew.dropna().mean():.0f} kt/month "
          f"({SX_EW_SHARE:.0%} of mine)")

    # 3. Smelter output
    smelter_output, utilization = compute_smelter_output(
        concentrate, data.copper_price_mt,
    )
    print(f"  Smelter output: avg {smelter_output.dropna().mean():.0f} kt/month")
    print(f"  Smelter utilization: avg {utilization.dropna().mean():.1%}")

    # 4. Scrap
    scrap = compute_scrap_supply(data.copper_price_mt)
    print(f"  Scrap supply: avg {scrap.dropna().mean():.0f} kt/month")

    # 5. Total refined
    total_refined = smelter_output + sxew + scrap
    print(f"  Total refined supply: avg {total_refined.dropna().mean():.0f} kt/month "
          f"({total_refined.dropna().mean() * 12:.0f} kt/year)")

    # TC/RC
    tcrc = _build_tcrc_monthly(index)

    return IndustryChainState(
        mine_supply_kt=mine_supply,
        concentrate_supply_kt=concentrate,
        sxew_production_kt=sxew,
        smelter_input_kt=pd.concat([concentrate, smelter_output], axis=1).min(axis=1),
        smelter_output_kt=smelter_output,
        scrap_supply_kt=scrap,
        total_refined_supply_kt=total_refined,
        smelter_utilization=utilization,
        tcrc_indicator=tcrc,
    )
