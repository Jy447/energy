"""
Scenario Analysis & Monte Carlo VaR

Stress test the hedge book under various price scenarios:
- Base case, crash (-20%, -40%), rally (+20%), sideways high vol, slow decline
- Monte Carlo simulation for Value-at-Risk (VaR) and Conditional VaR (CVaR)

Key insight for interviews: A well-hedged producer should have LOWER effective
price volatility across scenarios, even if the average effective price is slightly
below spot (cost of hedging). The "insurance premium" is the price of stability.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import (
    SCENARIOS, MC_N_PATHS, MC_CONFIDENCE,
    MONTHLY_PRODUCTION_MT, CASH_COST_PER_MT,
    COPPER_VOL_ANNUAL, RISK_FREE_RATE,
)
from hedge_strategies import HedgeBook, HedgePosition
from pricing import black76_put, black76_call


@dataclass
class ScenarioResult:
    scenario_name: str
    label: str
    spot_start: float                   # Starting spot price
    spot_end: float                     # Ending spot after shock
    price_path: pd.Series               # Monthly simulated prices
    unhedged_revenue: float             # Total revenue without hedges
    hedged_revenue: float               # Total revenue with hedges
    hedge_pnl: float                    # Pure hedge P&L
    effective_price_avg: float          # Average effective selling price
    unhedged_margin: float              # Unhedged revenue - cost
    hedged_margin: float                # Hedged revenue - cost
    protection_value: float             # Hedged margin - unhedged margin


def simulate_price_path(
    spot: float,
    months: int,
    drift: float = 0.0,
    vol: float = COPPER_VOL_ANNUAL,
    price_shock: float = 0.0,
    vol_shock: float = 0.0,
    seed: int = None,
) -> pd.Series:
    """Simulate a monthly price path using GBM.

    dS/S = mu*dt + sigma*dW
    With immediate price_shock at t=0, then GBM forward.

    Args:
        spot: Starting spot price
        months: Number of months to simulate
        drift: Annual drift (mu)
        vol: Annual volatility (sigma)
        price_shock: Immediate % shock at t=0 (e.g., -0.20 for -20%)
        vol_shock: Additive vol change (e.g., +0.15 for +15% vol points)
    """
    if seed is not None:
        np.random.seed(seed)

    shocked_spot = spot * (1 + price_shock)
    shocked_vol = max(vol + vol_shock, 0.05)  # Floor at 5% vol

    dt = 1 / 12  # Monthly steps
    prices = np.zeros(months + 1)
    prices[0] = shocked_spot

    z = np.random.standard_normal(months)
    for i in range(months):
        prices[i + 1] = prices[i] * np.exp(
            (drift - 0.5 * shocked_vol**2) * dt + shocked_vol * np.sqrt(dt) * z[i]
        )

    index = pd.date_range(start="2025-01-01", periods=months + 1, freq="MS")
    return pd.Series(prices, index=index, name="copper_price")


def evaluate_scenario(
    hedge_book: HedgeBook,
    price_path: pd.Series,
    monthly_production: float = MONTHLY_PRODUCTION_MT,
    cash_cost: float = CASH_COST_PER_MT,
) -> dict:
    """Evaluate a hedge book against a simulated price path.

    Returns dict with revenue, P&L, and margin metrics.
    """
    horizon = min(hedge_book.production_horizon_months, len(price_path) - 1)

    # Physical revenue: sell production at spot each month
    monthly_prices = price_path.iloc[1:horizon + 1]  # Skip t=0 (today's spot)
    physical_revenue = (monthly_prices * monthly_production).sum()

    # Hedge P&L
    hedge_pnl = 0.0
    for pos in hedge_book.positions:
        month_idx = pos.delivery_month
        if month_idx > horizon or month_idx >= len(price_path):
            continue
        settle_price = price_path.iloc[month_idx]

        if pos.option_type is None:
            # Futures: profit = (entry - settle) * qty (short hedge)
            pnl = (pos.entry_price - settle_price) * pos.quantity_mt
        elif pos.option_type == "put":
            # Put payoff at expiry - premium
            payoff = max(pos.strike_put - settle_price, 0.0)
            pnl = (payoff - pos.premium_paid) * pos.quantity_mt
        elif pos.option_type == "collar":
            # Long put payoff - short call payoff - premium
            put_payoff = max(pos.strike_put - settle_price, 0.0)
            call_payoff = max(settle_price - pos.strike_call, 0.0)
            pnl = (put_payoff - call_payoff - pos.premium_paid) * pos.quantity_mt
        else:
            pnl = 0.0

        hedge_pnl += pnl

    total_cost = cash_cost * monthly_production * horizon
    hedged_revenue = physical_revenue + hedge_pnl

    return {
        "physical_revenue": physical_revenue,
        "hedge_pnl": hedge_pnl,
        "hedged_revenue": hedged_revenue,
        "unhedged_margin": physical_revenue - total_cost,
        "hedged_margin": hedged_revenue - total_cost,
        "effective_price_avg": hedged_revenue / (monthly_production * horizon),
        "unhedged_price_avg": physical_revenue / (monthly_production * horizon),
    }


def run_scenario(
    scenario_name: str,
    scenario_params: dict,
    hedge_book: HedgeBook,
    spot: float,
    horizon: int = 12,
    seed: int = 42,
) -> ScenarioResult:
    """Run a single scenario."""
    path = simulate_price_path(
        spot=spot,
        months=horizon,
        price_shock=scenario_params["price_shock"],
        vol_shock=scenario_params["vol_shock"],
        seed=seed,
    )

    metrics = evaluate_scenario(hedge_book, path)

    return ScenarioResult(
        scenario_name=scenario_name,
        label=scenario_params["label"],
        spot_start=spot,
        spot_end=path.iloc[-1],
        price_path=path,
        unhedged_revenue=metrics["physical_revenue"],
        hedged_revenue=metrics["hedged_revenue"],
        hedge_pnl=metrics["hedge_pnl"],
        effective_price_avg=metrics["effective_price_avg"],
        unhedged_margin=metrics["unhedged_margin"],
        hedged_margin=metrics["hedged_margin"],
        protection_value=metrics["hedged_margin"] - metrics["unhedged_margin"],
    )


def run_all_scenarios(
    hedge_books: dict[str, HedgeBook],
    spot: float,
    scenarios: dict = None,
    horizon: int = 12,
) -> pd.DataFrame:
    """Run all strategies across all scenarios.

    Returns comparison DataFrame:
    - Rows: scenarios
    - Column groups: per strategy (effective_price, margin, protection_value)
    """
    if scenarios is None:
        scenarios = SCENARIOS

    results = []
    for sc_name, sc_params in scenarios.items():
        row = {"scenario": sc_params["label"]}
        for strat_name, book in hedge_books.items():
            res = run_scenario(sc_name, sc_params, book, spot, horizon)
            row[f"{strat_name}_eff_price"] = res.effective_price_avg
            row[f"{strat_name}_margin"] = res.hedged_margin
            row[f"{strat_name}_protection"] = res.protection_value
        # Also compute unhedged
        path = simulate_price_path(
            spot, horizon,
            price_shock=sc_params["price_shock"],
            vol_shock=sc_params["vol_shock"],
            seed=42,
        )
        unhedged_rev = (path.iloc[1:horizon + 1] * MONTHLY_PRODUCTION_MT).sum()
        unhedged_cost = CASH_COST_PER_MT * MONTHLY_PRODUCTION_MT * horizon
        row["unhedged_eff_price"] = unhedged_rev / (MONTHLY_PRODUCTION_MT * horizon)
        row["unhedged_margin"] = unhedged_rev - unhedged_cost
        results.append(row)

    return pd.DataFrame(results).set_index("scenario")


def monte_carlo_var(
    hedge_book: HedgeBook,
    spot: float,
    vol: float = COPPER_VOL_ANNUAL,
    horizon_months: int = 12,
    n_paths: int = MC_N_PATHS,
    confidence: float = MC_CONFIDENCE,
    seed: int = 42,
) -> dict:
    """Monte Carlo VaR and CVaR for the hedge portfolio.

    Simulates n_paths price paths and evaluates hedge P&L on each.
    VaR = quantile loss at (1-confidence) level.
    CVaR = expected loss beyond VaR (Expected Shortfall).
    """
    np.random.seed(seed)

    margins = np.zeros(n_paths)
    hedge_pnls = np.zeros(n_paths)

    for i in range(n_paths):
        path = simulate_price_path(spot, horizon_months, vol=vol, seed=None)
        metrics = evaluate_scenario(hedge_book, path)
        margins[i] = metrics["hedged_margin"]
        hedge_pnls[i] = metrics["hedge_pnl"]

    # VaR on margin (loss is negative margin)
    var_level = 1 - confidence
    margin_var = np.percentile(margins, var_level * 100)
    margin_cvar = margins[margins <= margin_var].mean() if (margins <= margin_var).any() else margin_var

    # Also compute unhedged for comparison
    unhedged_margins = np.zeros(n_paths)
    np.random.seed(seed)
    for i in range(n_paths):
        path = simulate_price_path(spot, horizon_months, vol=vol, seed=None)
        monthly_prices = path.iloc[1:horizon_months + 1]
        rev = (monthly_prices * MONTHLY_PRODUCTION_MT).sum()
        cost = CASH_COST_PER_MT * MONTHLY_PRODUCTION_MT * horizon_months
        unhedged_margins[i] = rev - cost

    unhedged_var = np.percentile(unhedged_margins, var_level * 100)
    unhedged_cvar = unhedged_margins[unhedged_margins <= unhedged_var].mean() \
        if (unhedged_margins <= unhedged_var).any() else unhedged_var

    return {
        "strategy": hedge_book.strategy_name,
        "n_paths": n_paths,
        "confidence": confidence,
        "horizon_months": horizon_months,
        "hedged_margin_mean": margins.mean(),
        "hedged_margin_std": margins.std(),
        "hedged_var": margin_var,
        "hedged_cvar": margin_cvar,
        "unhedged_margin_mean": unhedged_margins.mean(),
        "unhedged_margin_std": unhedged_margins.std(),
        "unhedged_var": unhedged_var,
        "unhedged_cvar": unhedged_cvar,
        "var_reduction_pct": (1 - abs(margin_var) / abs(unhedged_var)) * 100
        if unhedged_var != 0 else 0,
        "margin_distribution": margins,
        "unhedged_distribution": unhedged_margins,
    }
