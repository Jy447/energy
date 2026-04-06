"""
Hedge Strategies for a Copper Producer

Four strategies commonly used by mining companies:
1. Layered Futures Hedge — short futures with declining ratio by tenor
2. Put Protection — buy OTM puts to protect downside, keep upside
3. Zero-Cost Collar — long put + short call, net zero premium
4. Rolling Quarterly Hedge — 3-month futures rolled every quarter

All strategies assume PRODUCER hedging (short exposure to copper price).
"""
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from config import (
    MONTHLY_PRODUCTION_MT, TARGET_HEDGE_RATIO, MAX_HEDGE_TENOR_MONTHS,
    LME_CONTRACT_SIZE_MT, RISK_FREE_RATE, COPPER_VOL_ANNUAL,
    FUTURES_LAYER_RATIOS, PUT_STRIKE_PCT, COLLAR_PUT_PCT,
    ROLLING_HEDGE_MONTHS, ROLLING_HEDGE_RATIO,
)
from forward_curve import ForwardCurve
from pricing import black76_put, black76_call, price_collar, find_zero_cost_collar, greeks


@dataclass
class HedgePosition:
    """A single hedge position (one contract/month bucket)."""
    position_id: str
    strategy: str                       # "futures", "put", "collar", "rolling"
    entry_date: pd.Timestamp
    expiry_date: pd.Timestamp
    delivery_month: int                 # Months from entry (1-24)
    direction: str                      # "short" for producer hedge
    quantity_mt: float                  # Tonnes hedged in this bucket
    n_contracts: int                    # Number of LME lots
    entry_price: float                  # Forward price at entry ($/tonne)
    strike_put: Optional[float] = None
    strike_call: Optional[float] = None
    premium_paid: float = 0.0          # Net premium per tonne (+ = paid, - = received)
    option_type: Optional[str] = None  # "put", "collar", or None for futures


@dataclass
class HedgeBook:
    """Complete hedge book for a strategy."""
    positions: list[HedgePosition]
    strategy_name: str
    total_hedged_mt: float
    hedge_ratio: float                  # Total hedged / total production over horizon
    total_premium: float                # Total premium paid (all positions)
    inception_date: pd.Timestamp
    production_horizon_months: int

    @property
    def n_positions(self) -> int:
        return len(self.positions)

    def summary(self) -> pd.DataFrame:
        """Summary table of all positions."""
        rows = []
        for p in self.positions:
            rows.append({
                "id": p.position_id,
                "month": p.delivery_month,
                "expiry": p.expiry_date.strftime("%Y-%m"),
                "qty_mt": p.quantity_mt,
                "contracts": p.n_contracts,
                "fwd_price": p.entry_price,
                "strike_put": p.strike_put,
                "strike_call": p.strike_call,
                "premium_mt": p.premium_paid,
                "type": p.option_type or "futures",
            })
        return pd.DataFrame(rows)


def _n_contracts(quantity_mt: float) -> int:
    """Round to nearest LME lot."""
    return max(1, round(quantity_mt / LME_CONTRACT_SIZE_MT))


def build_futures_hedge(
    curve: ForwardCurve,
    monthly_production: float = MONTHLY_PRODUCTION_MT,
    layer_ratios: dict = None,
    max_tenor: int = 12,
) -> HedgeBook:
    """Layered futures hedge: short futures with declining ratio by tenor.

    Default layers:
      Months 1-3: 80% of production hedged
      Months 4-6: 60%
      Months 7-12: 40%
    """
    if layer_ratios is None:
        layer_ratios = FUTURES_LAYER_RATIOS

    positions = []
    total_hedged = 0.0

    for (m_start, m_end), ratio in layer_ratios.items():
        for month in range(m_start, min(m_end, max_tenor) + 1):
            if month > len(curve.forward_prices):
                break
            qty = monthly_production * ratio
            fwd = curve.forward_prices[month - 1]

            pos = HedgePosition(
                position_id=f"FUT_M{month:02d}",
                strategy="futures",
                entry_date=curve.observation_date,
                expiry_date=curve.observation_date + pd.DateOffset(months=month),
                delivery_month=month,
                direction="short",
                quantity_mt=qty,
                n_contracts=_n_contracts(qty),
                entry_price=fwd,
            )
            positions.append(pos)
            total_hedged += qty

    total_production = monthly_production * max_tenor
    return HedgeBook(
        positions=positions,
        strategy_name="Layered Futures",
        total_hedged_mt=total_hedged,
        hedge_ratio=total_hedged / total_production,
        total_premium=0.0,  # No premium for futures
        inception_date=curve.observation_date,
        production_horizon_months=max_tenor,
    )


def build_put_protection(
    curve: ForwardCurve,
    monthly_production: float = MONTHLY_PRODUCTION_MT,
    hedge_ratio: float = TARGET_HEDGE_RATIO,
    strike_pct: float = PUT_STRIKE_PCT,
    sigma: float = COPPER_VOL_ANNUAL,
    r: float = RISK_FREE_RATE,
    max_tenor: int = 12,
) -> HedgeBook:
    """Buy OTM puts for each delivery month.

    Producer pays premium upfront but retains full upside exposure.
    Floor price = strike - premium.
    """
    positions = []
    total_hedged = 0.0
    total_premium = 0.0

    for month in range(1, max_tenor + 1):
        if month > len(curve.forward_prices):
            break
        fwd = curve.forward_prices[month - 1]
        K = fwd * strike_pct
        T = month / 12.0
        qty = monthly_production * hedge_ratio

        prem = black76_put(fwd, K, T, r, sigma)

        pos = HedgePosition(
            position_id=f"PUT_M{month:02d}",
            strategy="put",
            entry_date=curve.observation_date,
            expiry_date=curve.observation_date + pd.DateOffset(months=month),
            delivery_month=month,
            direction="short",
            quantity_mt=qty,
            n_contracts=_n_contracts(qty),
            entry_price=fwd,
            strike_put=K,
            premium_paid=prem,
            option_type="put",
        )
        positions.append(pos)
        total_hedged += qty
        total_premium += prem * qty

    total_production = monthly_production * max_tenor
    return HedgeBook(
        positions=positions,
        strategy_name="Put Protection",
        total_hedged_mt=total_hedged,
        hedge_ratio=total_hedged / total_production,
        total_premium=total_premium,
        inception_date=curve.observation_date,
        production_horizon_months=max_tenor,
    )


def build_collar(
    curve: ForwardCurve,
    monthly_production: float = MONTHLY_PRODUCTION_MT,
    hedge_ratio: float = TARGET_HEDGE_RATIO,
    put_pct: float = COLLAR_PUT_PCT,
    sigma: float = COPPER_VOL_ANNUAL,
    r: float = RISK_FREE_RATE,
    zero_cost: bool = True,
    max_tenor: int = 12,
) -> HedgeBook:
    """Producer collar: long put (floor) + short call (cap).

    If zero_cost=True, finds K_call such that call premium = put premium.
    Producer is protected below floor, gives up upside above cap.
    """
    positions = []
    total_hedged = 0.0
    total_premium = 0.0

    for month in range(1, max_tenor + 1):
        if month > len(curve.forward_prices):
            break
        fwd = curve.forward_prices[month - 1]
        K_put = fwd * put_pct
        T = month / 12.0
        qty = monthly_production * hedge_ratio

        if zero_cost:
            K_call = find_zero_cost_collar(fwd, K_put, T, r, sigma)
            net_prem = 0.0
        else:
            K_call = fwd * 1.10
            collar = price_collar(fwd, K_put, K_call, T, r, sigma)
            net_prem = -collar["net_premium"]  # positive = producer pays

        pos = HedgePosition(
            position_id=f"COL_M{month:02d}",
            strategy="collar",
            entry_date=curve.observation_date,
            expiry_date=curve.observation_date + pd.DateOffset(months=month),
            delivery_month=month,
            direction="short",
            quantity_mt=qty,
            n_contracts=_n_contracts(qty),
            entry_price=fwd,
            strike_put=K_put,
            strike_call=K_call,
            premium_paid=net_prem,
            option_type="collar",
        )
        positions.append(pos)
        total_hedged += qty
        total_premium += net_prem * qty

    total_production = monthly_production * max_tenor
    return HedgeBook(
        positions=positions,
        strategy_name="Zero-Cost Collar" if zero_cost else "Collar",
        total_hedged_mt=total_hedged,
        hedge_ratio=total_hedged / total_production,
        total_premium=total_premium,
        inception_date=curve.observation_date,
        production_horizon_months=max_tenor,
    )


def build_rolling_hedge(
    curve: ForwardCurve,
    monthly_production: float = MONTHLY_PRODUCTION_MT,
    hedge_ratio: float = ROLLING_HEDGE_RATIO,
    roll_months: list = None,
    max_tenor: int = 12,
) -> HedgeBook:
    """Rolling quarterly hedge: hedge in 3-month buckets, roll at expiry.

    Simpler than layered — only hold positions for the next quarter,
    then roll into the following quarter. Tracks roll yield
    (contango = positive for producer, backwardation = negative).
    """
    if roll_months is None:
        roll_months = ROLLING_HEDGE_MONTHS

    positions = []
    total_hedged = 0.0

    for roll_start in roll_months:
        if roll_start > max_tenor:
            break
        roll_end = min(roll_start + 2, max_tenor)

        for month in range(roll_start, roll_end + 1):
            if month > len(curve.forward_prices):
                break
            fwd = curve.forward_prices[month - 1]
            qty = monthly_production * hedge_ratio

            pos = HedgePosition(
                position_id=f"ROLL_Q{roll_start // 3 + 1}_M{month:02d}",
                strategy="rolling",
                entry_date=curve.observation_date,
                expiry_date=curve.observation_date + pd.DateOffset(months=month),
                delivery_month=month,
                direction="short",
                quantity_mt=qty,
                n_contracts=_n_contracts(qty),
                entry_price=fwd,
            )
            positions.append(pos)
            total_hedged += qty

    total_production = monthly_production * max_tenor
    return HedgeBook(
        positions=positions,
        strategy_name="Rolling Quarterly",
        total_hedged_mt=total_hedged,
        hedge_ratio=total_hedged / total_production,
        total_premium=0.0,
        inception_date=curve.observation_date,
        production_horizon_months=max_tenor,
    )


def build_all_strategies(curve: ForwardCurve) -> dict[str, HedgeBook]:
    """Build all four hedge strategies from a single forward curve."""
    return {
        "futures": build_futures_hedge(curve),
        "put": build_put_protection(curve),
        "collar": build_collar(curve),
        "rolling": build_rolling_hedge(curve),
    }
