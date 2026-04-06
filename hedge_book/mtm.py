"""
Mark-to-Market (MTM) Engine

Daily MTM is the core of commodity risk management:
- Revalue all positions at current market prices
- Track unrealized P&L (open positions) and realized P&L (expired)
- Compute effective selling price = (physical revenue + hedge P&L) / production

For a PRODUCER hedge (short futures/long puts):
- Futures MTM = (entry_price - current_price) * quantity  (profit when price falls)
- Put MTM = max(strike - current_price, 0) - premium_paid  (per tonne, at expiry)
- Collar MTM = put_payoff - call_payoff  (at expiry)
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import (
    MONTHLY_PRODUCTION_MT, CASH_COST_PER_MT, RISK_FREE_RATE,
    COPPER_VOL_ANNUAL, LBS_PER_MT,
)
from hedge_strategies import HedgeBook, HedgePosition
from pricing import black76_put, black76_call


@dataclass
class MTMResult:
    """Results of mark-to-market across the hedge horizon."""
    daily_pnl: pd.DataFrame            # Per-position daily MTM
    total_hedge_pnl: pd.Series          # Total hedge P&L per day
    physical_revenue: pd.Series         # Revenue from selling copper at spot
    hedged_revenue: pd.Series           # Physical + hedge P&L
    effective_price: pd.Series          # Hedged revenue / production ($/tonne)
    cash_cost: pd.Series                # Production cost per period
    operating_margin: pd.Series         # Effective price - cash cost
    realized_pnl: pd.Series             # From expired positions
    unrealized_pnl: pd.Series           # From open positions


def _mtm_futures_position(
    pos: HedgePosition, current_price: float,
) -> float:
    """MTM for a short futures position (producer hedge).
    Profit when price falls: (entry - current) * qty.
    """
    return (pos.entry_price - current_price) * pos.quantity_mt


def _mtm_option_position(
    pos: HedgePosition, current_price: float,
    current_vol: float, time_to_expiry_years: float,
    r: float = RISK_FREE_RATE,
) -> float:
    """MTM for an option position. Uses Black-76 repricing if before expiry,
    intrinsic value at expiry.
    """
    if pos.option_type == "put":
        if time_to_expiry_years <= 0:
            value = max(pos.strike_put - current_price, 0.0)
        else:
            value = black76_put(
                current_price, pos.strike_put, time_to_expiry_years,
                r, current_vol,
            )
        return (value - pos.premium_paid) * pos.quantity_mt

    elif pos.option_type == "collar":
        if time_to_expiry_years <= 0:
            put_payoff = max(pos.strike_put - current_price, 0.0)
            call_payoff = max(current_price - pos.strike_call, 0.0)
        else:
            put_payoff = black76_put(
                current_price, pos.strike_put, time_to_expiry_years,
                r, current_vol,
            )
            call_payoff = black76_call(
                current_price, pos.strike_call, time_to_expiry_years,
                r, current_vol,
            )
        # Producer: long put, short call
        return (put_payoff - call_payoff - pos.premium_paid) * pos.quantity_mt

    return 0.0


def compute_daily_mtm(
    hedge_book: HedgeBook,
    price_history: pd.DataFrame,
    vol: float = COPPER_VOL_ANNUAL,
    monthly_production: float = MONTHLY_PRODUCTION_MT,
    cash_cost: float = CASH_COST_PER_MT,
    price_col: str = "Close",
    convert_lbs_to_mt: bool = True,
    backtest_months: int = 12,
) -> MTMResult:
    """Run daily MTM across all positions in the hedge book.

    Uses the last `backtest_months` months of price history as a backtest:
    pretend the hedge was placed at T-12M and evaluate against actual prices.

    Args:
        hedge_book: The hedge book to evaluate
        price_history: DataFrame with DatetimeIndex and price_col column
        vol: Annualized volatility for option repricing
        monthly_production: Monthly production in tonnes
        cash_cost: All-in sustaining cost per tonne
        convert_lbs_to_mt: If True, multiply prices by LBS_PER_MT (COMEX quotes in $/lb)
        backtest_months: Number of months of history to use as backtest
    """
    # Use last N months of actual prices as backtest window
    end_date = price_history.index[-1]
    start_date = end_date - pd.DateOffset(months=backtest_months)
    mask = price_history.index >= start_date
    prices = price_history.loc[mask, price_col].copy()

    if convert_lbs_to_mt:
        prices = prices * LBS_PER_MT

    # Map position expiry dates to the backtest window
    # Position month N -> N/12 of the way through the backtest window
    backtest_start = prices.index[0]
    backtest_end = prices.index[-1]
    backtest_days = (backtest_end - backtest_start).days

    # Daily MTM for each position
    position_mtms = {}

    for pos in hedge_book.positions:
        mtm_series = pd.Series(0.0, index=prices.index, name=pos.position_id)
        # Map delivery month to a date within the backtest window
        frac = pos.delivery_month / hedge_book.production_horizon_months
        expiry = backtest_start + pd.Timedelta(days=int(backtest_days * frac))

        for date, price in prices.items():
            days_to_expiry = (expiry - date).days
            tte_years = max(days_to_expiry, 0) / 365.0

            if date > expiry:
                # Position expired — hold final realized value
                continue

            if pos.option_type is None:
                # Futures
                mtm_series[date] = _mtm_futures_position(pos, price)
            else:
                # Option / Collar
                mtm_series[date] = _mtm_option_position(
                    pos, price, vol, tte_years,
                )

        # Forward-fill expired positions with their last live value
        mtm_series = mtm_series.replace(0.0, np.nan).ffill().fillna(0.0)
        position_mtms[pos.position_id] = mtm_series

    daily_pnl = pd.DataFrame(position_mtms)
    total_hedge_pnl = daily_pnl.sum(axis=1)

    # Total production over the hedge horizon
    total_production = monthly_production * hedge_book.production_horizon_months

    # Physical revenue per day (spread evenly across trading days)
    n_trading_days = len(prices)
    daily_production = total_production / n_trading_days
    physical_revenue = prices * daily_production

    # Effective price = spot + hedge_pnl_per_tonne
    # hedge_pnl is total $ for all positions; normalize by total hedged tonnes
    hedge_pnl_per_tonne = total_hedge_pnl / hedge_book.total_hedged_mt
    effective_price = prices + hedge_pnl_per_tonne

    # Hedged revenue = what the producer actually gets
    hedged_revenue = effective_price * daily_production

    operating_margin = effective_price - cash_cost

    # Split realized vs unrealized (simplified: all unrealized until expiry)
    realized = pd.Series(0.0, index=prices.index)
    unrealized = total_hedge_pnl.copy()

    return MTMResult(
        daily_pnl=daily_pnl,
        total_hedge_pnl=total_hedge_pnl,
        physical_revenue=physical_revenue,
        hedged_revenue=hedged_revenue,
        effective_price=effective_price,
        cash_cost=pd.Series(cash_cost, index=prices.index),
        operating_margin=operating_margin,
        realized_pnl=realized,
        unrealized_pnl=unrealized,
    )


def compare_strategies(
    mtm_results: dict[str, MTMResult],
) -> pd.DataFrame:
    """Compare MTM results across strategies.

    Returns summary DataFrame with key metrics per strategy.
    """
    rows = []
    for name, mtm in mtm_results.items():
        eff = mtm.effective_price.dropna()
        hedge_pnl = mtm.total_hedge_pnl.dropna()
        margin = mtm.operating_margin.dropna()

        rows.append({
            "strategy": name,
            "avg_effective_price": eff.mean(),
            "min_effective_price": eff.min(),
            "max_effective_price": eff.max(),
            "effective_price_vol": eff.std(),
            "total_hedge_pnl": hedge_pnl.iloc[-1] if len(hedge_pnl) > 0 else 0,
            "avg_margin": margin.mean(),
            "min_margin": margin.min(),
            "margin_at_risk_5pct": margin.quantile(0.05),
        })

    return pd.DataFrame(rows).set_index("strategy")
