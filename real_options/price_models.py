"""
Stochastic Price & Cost Models for Mine Valuation

Two correlated processes:
  1. Copper price: GBM or Ornstein-Uhlenbeck (mean-reverting)
  2. Operating cost: mean-reverting (energy, labor, consumables)

The correlation between price and cost matters:
  - Positive corr: costs rise in booms (energy, labor shortage)
  - This REDUCES the option value vs independent processes
"""
import numpy as np
from dataclasses import dataclass

from config import (
    SPOT_PRICE, PRICE_DRIFT, PRICE_VOL, MEAN_REVERSION_SPEED,
    COST_MEAN, COST_VOL, COST_MEAN_REVERSION, COST_PRICE_CORR,
    MINE_LIFE_YEARS, N_STEPS_PER_YEAR, N_PATHS, SEED,
)


@dataclass
class SimulatedPaths:
    """Monte Carlo simulation results."""
    price_paths: np.ndarray             # (n_paths, n_steps+1) copper prices
    cost_paths: np.ndarray              # (n_paths, n_steps+1) operating costs
    margin_paths: np.ndarray            # price - cost
    time_grid: np.ndarray               # (n_steps+1,) time in years
    dt: float                           # Time step size
    n_paths: int
    n_steps: int


def simulate_gbm_mean_reverting(
    spot: float = SPOT_PRICE,
    drift: float = PRICE_DRIFT,
    vol: float = PRICE_VOL,
    kappa: float = MEAN_REVERSION_SPEED,
    cost_mean: float = COST_MEAN,
    cost_vol: float = COST_VOL,
    cost_kappa: float = COST_MEAN_REVERSION,
    corr: float = COST_PRICE_CORR,
    n_years: int = MINE_LIFE_YEARS,
    steps_per_year: int = N_STEPS_PER_YEAR,
    n_paths: int = N_PATHS,
    seed: int = SEED,
    use_mean_reversion: bool = True,
) -> SimulatedPaths:
    """Simulate correlated price and cost paths.

    Price process (log-normal with optional mean reversion):
      GBM:  d(ln S) = (mu - 0.5*sigma^2)*dt + sigma*dW1
      MR:   d(ln S) = kappa*(ln(theta) - ln(S))*dt + sigma*dW1

    Cost process (Ornstein-Uhlenbeck):
      dC = kappa_c * (theta_c - C) * dt + sigma_c * C * dW2

    Correlation: corr(dW1, dW2) = rho
    """
    np.random.seed(seed)

    n_steps = n_years * steps_per_year
    dt = 1.0 / steps_per_year
    sqrt_dt = np.sqrt(dt)

    # Correlated normal random variables via Cholesky
    z1 = np.random.standard_normal((n_paths, n_steps))
    z2_indep = np.random.standard_normal((n_paths, n_steps))
    z2 = corr * z1 + np.sqrt(1 - corr**2) * z2_indep

    # Price paths
    ln_prices = np.zeros((n_paths, n_steps + 1))
    ln_prices[:, 0] = np.log(spot)
    ln_theta = np.log(spot * np.exp(drift * n_years) ** (1.0 / n_years))

    for t in range(n_steps):
        if use_mean_reversion:
            # Mean-reverting in log space
            drift_t = kappa * (ln_theta - ln_prices[:, t]) - 0.5 * vol**2
        else:
            drift_t = drift - 0.5 * vol**2
        ln_prices[:, t + 1] = ln_prices[:, t] + drift_t * dt + vol * sqrt_dt * z1[:, t]

    prices = np.exp(ln_prices)

    # Cost paths (Ornstein-Uhlenbeck on level)
    costs = np.zeros((n_paths, n_steps + 1))
    costs[:, 0] = cost_mean

    for t in range(n_steps):
        dc = cost_kappa * (cost_mean - costs[:, t]) * dt + \
             cost_vol * costs[:, t] * sqrt_dt * z2[:, t]
        costs[:, t + 1] = np.maximum(costs[:, t] + dc, cost_mean * 0.5)

    margins = prices - costs
    time_grid = np.linspace(0, n_years, n_steps + 1)

    return SimulatedPaths(
        price_paths=prices,
        cost_paths=costs,
        margin_paths=margins,
        time_grid=time_grid,
        dt=dt,
        n_paths=n_paths,
        n_steps=n_steps,
    )


def simulate_simple_gbm(
    spot: float = SPOT_PRICE,
    drift: float = PRICE_DRIFT,
    vol: float = PRICE_VOL,
    n_years: int = MINE_LIFE_YEARS,
    steps_per_year: int = N_STEPS_PER_YEAR,
    n_paths: int = N_PATHS,
    seed: int = SEED,
) -> np.ndarray:
    """Simple GBM paths (no cost process). Returns (n_paths, n_steps+1)."""
    np.random.seed(seed)
    n_steps = n_years * steps_per_year
    dt = 1.0 / steps_per_year

    z = np.random.standard_normal((n_paths, n_steps))
    ln_s = np.zeros((n_paths, n_steps + 1))
    ln_s[:, 0] = np.log(spot)

    for t in range(n_steps):
        ln_s[:, t + 1] = ln_s[:, t] + (drift - 0.5 * vol**2) * dt + vol * np.sqrt(dt) * z[:, t]

    return np.exp(ln_s)
