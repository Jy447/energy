"""
LME Spread Trading Strategy

=== HOW SPREAD TRADING WORKS ===

A "spread" = simultaneous LONG and SHORT of two related contracts.
For copper, the key spread is CASH vs 3-MONTH (Cash-3M).

BACKWARDATION (Cash > 3M, spread > 0):
  - Physical market is TIGHT (low inventory, strong demand)
  - Holders of physical copper earn a premium for delivering now
  - Signal: go LONG the spread (buy cash, sell 3M)
  - You profit as the spread widens further

CONTANGO (Cash < 3M, spread < 0):
  - Physical market has SURPLUS (high inventory, weak demand)
  - Storage costs dominate: 3M price > cash price
  - Signal: go SHORT the spread (sell cash, buy 3M)
  - You profit as the contango deepens

=== THREE SIGNALS WE USE ===

1. Inventory Momentum: 5-day change in LME stocks
   - Dropping stocks -> backwardation -> long spread
   - Building stocks -> contango -> short spread

2. Warrant Cancellation Rate: % of total stock cancelled
   - >30% cancelled -> imminent draws -> long spread
   - <10% cancelled -> stable inventory -> short spread

3. Spread Z-Score: mean-reversion of the cash-3M spread
   - Z > 1.5 -> spread is rich -> short spread (mean revert)
   - Z < -1.5 -> spread is cheap -> long spread (mean revert)

Combined signal = weighted average of all three.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import (
    CASH_3M_SIGNAL_WINDOW, CASH_3M_ENTRY_Z, CASH_3M_EXIT_Z,
    INVENTORY_CHANGE_LOOKBACK, WARRANT_CANCEL_THRESHOLD,
    SPREAD_POSITION_SIZE_LOTS, LME_COPPER_LOT,
    TRANSACTION_COST_PER_LOT, CARRY_COST_BPS,
)


@dataclass
class SpreadSignal:
    """Combined spread trading signal."""
    inventory_signal: pd.Series        # -1 to +1 (positive = long spread)
    warrant_signal: pd.Series          # -1 to +1
    zscore_signal: pd.Series           # -1 to +1 (mean-reversion)
    combined_signal: pd.Series         # Weighted average
    position: pd.Series                # -1, 0, +1 (discrete position)


@dataclass
class BacktestResult:
    daily_pnl: pd.Series
    cumulative_pnl: pd.Series
    position: pd.Series
    spread: pd.Series
    n_trades: int
    sharpe: float
    max_drawdown: float
    win_rate: float
    avg_trade_pnl: float
    total_pnl: float
    details: dict


def compute_inventory_signal(df: pd.DataFrame) -> pd.Series:
    """Signal from inventory changes.

    Logic: dropping inventory = physical tightness = go long spread
    """
    inv_change = df["total_stocks_kt"].diff(INVENTORY_CHANGE_LOOKBACK)
    inv_z = (inv_change - inv_change.rolling(60).mean()) / \
            (inv_change.rolling(60).std() + 1e-10)

    # Negative change (draws) -> positive signal (long spread)
    signal = -inv_z.clip(-3, 3) / 3  # Normalize to [-1, 1]
    return signal.fillna(0)


def compute_warrant_signal(df: pd.DataFrame) -> pd.Series:
    """Signal from warrant cancellation rate.

    High cancellation = metal leaving warehouse = physical demand = long spread
    """
    cancel_rate = df["cancelled_pct"]
    # Above threshold -> long signal
    signal = (cancel_rate - 0.15) / 0.15  # Centered at 15% base rate
    return signal.clip(-1, 1).fillna(0)


def compute_zscore_signal(df: pd.DataFrame) -> pd.Series:
    """Mean-reversion signal on the cash-3M spread.

    Extreme spreads tend to revert. We trade AGAINST the extreme.
    """
    spread = df["cash_3m_spread"]
    ma = spread.rolling(CASH_3M_SIGNAL_WINDOW).mean()
    std = spread.rolling(CASH_3M_SIGNAL_WINDOW).std()
    z = (spread - ma) / (std + 1e-10)

    # High z-score = spread is rich = short spread (sell cash, buy 3M)
    # Low z-score = spread is cheap = long spread
    # This is CONTRARIAN (mean-reversion)
    signal = -z.clip(-3, 3) / 3
    return signal.fillna(0)


def generate_signals(
    df: pd.DataFrame,
    w_inventory: float = 0.4,
    w_warrant: float = 0.3,
    w_zscore: float = 0.3,
) -> SpreadSignal:
    """Generate combined spread trading signal."""
    inv_sig = compute_inventory_signal(df)
    war_sig = compute_warrant_signal(df)
    z_sig = compute_zscore_signal(df)

    combined = w_inventory * inv_sig + w_warrant * war_sig + w_zscore * z_sig

    # Discrete position: +1 (long spread), -1 (short spread), 0 (flat)
    position = pd.Series(0.0, index=df.index)
    position[combined > 0.3] = 1.0    # Long spread
    position[combined < -0.3] = -1.0  # Short spread

    return SpreadSignal(
        inventory_signal=inv_sig,
        warrant_signal=war_sig,
        zscore_signal=z_sig,
        combined_signal=combined,
        position=position,
    )


def backtest_spread(
    df: pd.DataFrame,
    signals: SpreadSignal,
    position_size_lots: int = SPREAD_POSITION_SIZE_LOTS,
    cost_per_lot: float = TRANSACTION_COST_PER_LOT,
    carry_bps: float = CARRY_COST_BPS,
) -> BacktestResult:
    """Backtest the spread trading strategy.

    P&L for spread trade:
      Long spread: profit = spread_change * position_size
        (you own cash, short 3M -> profit when spread widens)
      Short spread: profit = -spread_change * position_size

    Transaction costs: paid on entry and exit.
    Carry cost: daily financing cost for holding the position.
    """
    spread = df["cash_3m_spread"]
    position = signals.position
    position_tonnes = position * position_size_lots * LME_COPPER_LOT

    # Daily spread change
    spread_change = spread.diff().fillna(0)

    # Gross P&L: position * spread change (in $/day)
    gross_pnl = position_tonnes.shift(1) * spread_change

    # Transaction costs: on position changes
    position_change = position.diff().fillna(0).abs()
    n_lots_traded = position_change * position_size_lots
    txn_cost = n_lots_traded * cost_per_lot * 2  # Both legs

    # Carry cost: daily financing
    notional = position_tonnes.abs() * df["close_mt"]
    daily_carry = notional * carry_bps / 10000

    # Net P&L
    net_pnl = gross_pnl - txn_cost - daily_carry
    cum_pnl = net_pnl.cumsum()

    # Metrics
    n_trades = int(position_change[position_change > 0].count())
    trading_days = net_pnl[net_pnl != 0]

    if len(trading_days) > 0:
        sharpe = trading_days.mean() / (trading_days.std() + 1e-10) * np.sqrt(252)
        win_rate = (trading_days > 0).mean()
        avg_trade = trading_days.mean()
    else:
        sharpe = 0.0
        win_rate = 0.0
        avg_trade = 0.0

    # Max drawdown
    peak = cum_pnl.cummax()
    drawdown = cum_pnl - peak
    max_dd = drawdown.min()

    # Trade-level analysis
    trade_entries = position.diff().fillna(0)
    long_trades = (trade_entries > 0).sum()
    short_trades = (trade_entries < 0).sum()

    return BacktestResult(
        daily_pnl=net_pnl,
        cumulative_pnl=cum_pnl,
        position=position,
        spread=spread,
        n_trades=n_trades,
        sharpe=sharpe,
        max_drawdown=max_dd,
        win_rate=win_rate,
        avg_trade_pnl=avg_trade,
        total_pnl=cum_pnl.iloc[-1],
        details={
            "long_trades": long_trades,
            "short_trades": short_trades,
            "gross_pnl": gross_pnl.sum(),
            "total_txn_cost": txn_cost.sum(),
            "total_carry_cost": daily_carry.sum(),
            "avg_position_lots": position.abs().mean() * position_size_lots,
        },
    )
