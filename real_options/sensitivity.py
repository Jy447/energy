"""
Sensitivity Analysis — How option value changes with parameters.

Key sensitivities for interviews:
1. Volatility: Higher vol -> higher option value (more upside to capture)
2. Shutdown/restart costs: Higher switching costs -> lower option value
3. Discount rate: Higher rate -> lower NPV but relatively higher option premium
4. Cost correlation: Higher corr -> lower option value (less diversification)
"""
import numpy as np
import pandas as pd

from config import (
    SPOT_PRICE, PRICE_VOL, DISCOUNT_RATE,
    SHUTDOWN_COST, RESTART_COST, COST_PRICE_CORR,
    MINE_LIFE_YEARS, N_STEPS_PER_YEAR, N_PATHS,
)
from price_models import simulate_gbm_mean_reverting
from valuation import compute_static_npv, compute_lsmc_option


def sensitivity_volatility(
    vol_range: np.ndarray = None,
    n_paths: int = 2000,
) -> pd.DataFrame:
    """Option value vs price volatility."""
    if vol_range is None:
        vol_range = np.arange(0.10, 0.45, 0.05)

    results = []
    for vol in vol_range:
        sim = simulate_gbm_mean_reverting(vol=vol, n_paths=n_paths, seed=42)
        npv = compute_static_npv(sim)
        lsmc = compute_lsmc_option(sim)
        premium = lsmc.value - npv.value
        results.append({
            "volatility": vol,
            "npv": npv.value,
            "lsmc_value": lsmc.value,
            "premium": premium,
            "premium_pct": premium / abs(npv.value) * 100 if npv.value != 0 else 0,
        })
        print(f"  Vol={vol:.0%}: NPV=${npv.value / 1e6:,.0f}M, "
              f"LSMC=${lsmc.value / 1e6:,.0f}M, Premium={premium / 1e6:+,.0f}M")

    return pd.DataFrame(results)


def sensitivity_spot_price(
    price_range: np.ndarray = None,
    n_paths: int = 2000,
) -> pd.DataFrame:
    """Option value vs starting spot price."""
    if price_range is None:
        price_range = np.arange(5000, 15001, 1000)

    results = []
    for spot in price_range:
        sim = simulate_gbm_mean_reverting(spot=spot, n_paths=n_paths, seed=42)
        npv = compute_static_npv(sim)
        lsmc = compute_lsmc_option(sim)
        premium = lsmc.value - npv.value
        results.append({
            "spot_price": spot,
            "npv": npv.value,
            "lsmc_value": lsmc.value,
            "premium": premium,
            "premium_pct": premium / abs(npv.value) * 100 if npv.value != 0 else 0,
        })
        print(f"  Spot=${spot:,.0f}: NPV=${npv.value / 1e6:,.0f}M, "
              f"LSMC=${lsmc.value / 1e6:,.0f}M, Premium={premium / 1e6:+,.0f}M")

    return pd.DataFrame(results)


def sensitivity_switching_costs(
    cost_multipliers: np.ndarray = None,
    n_paths: int = 2000,
) -> pd.DataFrame:
    """Option value vs shutdown/restart cost multiplier."""
    if cost_multipliers is None:
        cost_multipliers = np.array([0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0])

    results = []
    sim = simulate_gbm_mean_reverting(n_paths=n_paths, seed=42)
    npv = compute_static_npv(sim)

    for mult in cost_multipliers:
        lsmc = compute_lsmc_option(
            sim,
            shutdown_cost=SHUTDOWN_COST * mult,
            restart_cost=RESTART_COST * mult,
        )
        premium = lsmc.value - npv.value
        results.append({
            "cost_multiplier": mult,
            "shutdown_cost_M": SHUTDOWN_COST * mult / 1e6,
            "restart_cost_M": RESTART_COST * mult / 1e6,
            "npv": npv.value,
            "lsmc_value": lsmc.value,
            "premium": premium,
            "premium_pct": premium / abs(npv.value) * 100 if npv.value != 0 else 0,
        })
        print(f"  Cost x{mult:.1f}: LSMC=${lsmc.value / 1e6:,.0f}M, "
              f"Premium={premium / 1e6:+,.0f}M")

    return pd.DataFrame(results)


def run_all_sensitivities(n_paths: int = 2000) -> dict[str, pd.DataFrame]:
    """Run all sensitivity analyses."""
    print("\n── Sensitivity: Volatility ──")
    vol = sensitivity_volatility(n_paths=n_paths)

    print("\n── Sensitivity: Spot Price ──")
    spot = sensitivity_spot_price(n_paths=n_paths)

    print("\n── Sensitivity: Switching Costs ──")
    costs = sensitivity_switching_costs(n_paths=n_paths)

    return {"volatility": vol, "spot_price": spot, "switching_costs": costs}
