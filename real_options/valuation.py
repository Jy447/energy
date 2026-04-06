"""
Mine Valuation: Static NPV vs Real Options (LSMC)

Three valuation approaches:
1. Static NPV — assumes mine runs continuously for full life
2. Simple Option — shutdown/restart based on fixed rules
3. LSMC Real Option — optimal shutdown/restart via Longstaff-Schwartz

The LSMC approach finds the OPTIMAL operating policy at each time step
by regressing continuation value on state variables (price, cost, status).

Key insight: Real Option Value > NPV because management can REACT to prices.
The difference = "optionality premium" = value of flexibility.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import (
    ANNUAL_PRODUCTION_KT, AISC, CASH_COST_BASE,
    SHUTDOWN_COST, RESTART_COST, ABANDON_COST,
    CARE_MAINTENANCE_ANNUAL, DISCOUNT_RATE, TAX_RATE, ROYALTY_RATE,
    MINE_LIFE_YEARS, N_STEPS_PER_YEAR, LSMC_BASIS_DEGREE,
)
from price_models import SimulatedPaths


@dataclass
class ValuationResult:
    """Valuation output for a single method."""
    method: str                         # "static_npv", "simple_option", "lsmc"
    value: float                        # Total mine value ($)
    value_per_tonne: float              # $/tonne of reserves
    annual_cashflows: np.ndarray        # Expected annual cashflows
    optionality_premium: float          # Value above static NPV (0 for NPV itself)
    optionality_premium_pct: float      # As % of NPV
    details: dict                       # Method-specific details


def compute_static_npv(
    sim: SimulatedPaths,
    production_kt: float = ANNUAL_PRODUCTION_KT,
    aisc: float = AISC,
    discount_rate: float = DISCOUNT_RATE,
    tax_rate: float = TAX_RATE,
    royalty_rate: float = ROYALTY_RATE,
) -> ValuationResult:
    """Static NPV: mine runs for full life regardless of price.

    No management flexibility — the "what if we just run it" case.
    This is the baseline that real options improve upon.
    """
    n_years = sim.price_paths.shape[1] // N_STEPS_PER_YEAR
    production_tonnes = production_kt * 1000

    # Average annual prices across paths (expected price per year)
    annual_prices = np.zeros((sim.n_paths, n_years))
    for y in range(n_years):
        start = y * N_STEPS_PER_YEAR
        end = (y + 1) * N_STEPS_PER_YEAR
        annual_prices[:, y] = sim.price_paths[:, start:end].mean(axis=1)

    # Annual cashflow per path
    revenue = annual_prices * production_tonnes
    royalties = revenue * royalty_rate
    operating_cost = aisc * production_tonnes
    pretax_profit = revenue - royalties - operating_cost
    tax = np.maximum(pretax_profit * tax_rate, 0)
    after_tax_cf = pretax_profit - tax

    # Discount factors
    df = np.array([(1 + discount_rate) ** -(y + 1) for y in range(n_years)])

    # NPV per path
    npv_per_path = (after_tax_cf * df).sum(axis=1)

    # Expected NPV
    expected_npv = npv_per_path.mean()
    expected_annual = after_tax_cf.mean(axis=0)

    total_reserves = production_kt * n_years * 1000

    return ValuationResult(
        method="static_npv",
        value=expected_npv,
        value_per_tonne=expected_npv / total_reserves,
        annual_cashflows=expected_annual,
        optionality_premium=0.0,
        optionality_premium_pct=0.0,
        details={
            "npv_per_path": npv_per_path,
            "npv_std": npv_per_path.std(),
            "npv_5th": np.percentile(npv_per_path, 5),
            "npv_95th": np.percentile(npv_per_path, 95),
            "prob_negative": (npv_per_path < 0).mean(),
        },
    )


def compute_simple_option(
    sim: SimulatedPaths,
    production_kt: float = ANNUAL_PRODUCTION_KT,
    aisc: float = AISC,
    shutdown_cost: float = SHUTDOWN_COST,
    restart_cost: float = RESTART_COST,
    care_maint: float = CARE_MAINTENANCE_ANNUAL,
    discount_rate: float = DISCOUNT_RATE,
    tax_rate: float = TAX_RATE,
    royalty_rate: float = ROYALTY_RATE,
) -> ValuationResult:
    """Simple rule-based option: shut down when margin < 0, restart when margin > 0.

    Rules:
    - Operating: produce if price > AISC, else shut down (pay shutdown cost)
    - Shut: pay care & maintenance. Restart if price > AISC + restart_margin
    - No abandonment in this simple version
    """
    n_steps = sim.n_steps
    dt = sim.dt
    production_tonnes = production_kt * 1000
    production_per_step = production_tonnes * dt
    restart_margin = 500  # $/tonne above AISC to trigger restart

    # Track state: 1 = operating, 0 = shut down
    state = np.ones(sim.n_paths, dtype=int)
    cashflows = np.zeros((sim.n_paths, n_steps))

    for t in range(n_steps):
        price = sim.price_paths[:, t + 1]
        cost = sim.cost_paths[:, t + 1]
        margin = price - cost

        # Operating mines: produce or shut down
        operating = state == 1
        producing = operating & (margin > 0)
        shutting = operating & (margin <= 0)

        # Revenue from producing mines
        rev = price * production_per_step
        roy = rev * royalty_rate
        op_cost = cost * production_per_step
        pretax = rev - roy - op_cost
        tax = np.maximum(pretax * tax_rate, 0)
        cf_produce = pretax - tax

        cashflows[producing, t] = cf_produce[producing]
        cashflows[shutting, t] = -shutdown_cost * dt  # Amortized shutdown cost
        state[shutting] = 0

        # Shut mines: pay care & maintenance or restart
        shut = state == 0
        restarting = shut & (margin > restart_margin)
        staying_shut = shut & ~restarting

        cashflows[staying_shut, t] = -care_maint * dt
        cashflows[restarting, t] = -restart_cost * dt  # Amortized restart cost
        state[restarting] = 1

    # Discount
    df = np.array([(1 + discount_rate) ** -(sim.time_grid[t + 1])
                   for t in range(n_steps)])
    npv_per_path = (cashflows * df).sum(axis=1)
    expected_npv = npv_per_path.mean()

    # Annual cashflows (aggregate monthly to annual)
    n_years = MINE_LIFE_YEARS
    annual_cf = np.zeros((sim.n_paths, n_years))
    for y in range(n_years):
        start = y * N_STEPS_PER_YEAR
        end = (y + 1) * N_STEPS_PER_YEAR
        if end <= n_steps:
            annual_cf[:, y] = cashflows[:, start:end].sum(axis=1)

    total_reserves = production_kt * n_years * 1000

    return ValuationResult(
        method="simple_option",
        value=expected_npv,
        value_per_tonne=expected_npv / total_reserves,
        annual_cashflows=annual_cf.mean(axis=0),
        optionality_premium=0.0,  # Will be filled by caller
        optionality_premium_pct=0.0,
        details={
            "npv_per_path": npv_per_path,
            "npv_std": npv_per_path.std(),
            "avg_shutdowns_per_path": None,  # Could track
        },
    )


def compute_lsmc_option(
    sim: SimulatedPaths,
    production_kt: float = ANNUAL_PRODUCTION_KT,
    aisc: float = AISC,
    shutdown_cost: float = SHUTDOWN_COST,
    restart_cost: float = RESTART_COST,
    abandon_cost: float = ABANDON_COST,
    care_maint: float = CARE_MAINTENANCE_ANNUAL,
    discount_rate: float = DISCOUNT_RATE,
    tax_rate: float = TAX_RATE,
    royalty_rate: float = ROYALTY_RATE,
    basis_degree: int = LSMC_BASIS_DEGREE,
) -> ValuationResult:
    """Longstaff-Schwartz Monte Carlo (LSMC) real option valuation.

    At each time step, regress continuation value on state variables
    to determine optimal operating policy.

    States: OPERATE (1), SHUT (0), ABANDONED (-1)
    Decisions at each step:
      - If operating: continue, shut down, or abandon
      - If shut: stay shut, restart, or abandon

    Continuation value = E[V(t+1) | state_t] estimated via polynomial regression.
    """
    n_steps = sim.n_steps
    dt = sim.dt
    production_tonnes = production_kt * 1000
    production_per_step = production_tonnes * dt
    one_step_df = 1.0 / (1 + discount_rate * dt)

    # Terminal values
    # At mine end: operating mine has salvage value 0, shut mine has closure cost
    value_if_operating = np.zeros(sim.n_paths)
    value_if_shut = np.full(sim.n_paths, -abandon_cost * 0.5)  # Partial closure
    value_if_abandoned = np.zeros(sim.n_paths)

    # Backward induction
    V_operate = value_if_operating.copy()
    V_shut = value_if_shut.copy()

    # Store optimal decisions for forward simulation
    optimal_decisions = np.zeros((sim.n_paths, n_steps), dtype=int)
    # 1 = operate, 0 = shut, -1 = abandon

    for t in range(n_steps - 1, -1, -1):
        price = sim.price_paths[:, t + 1]
        cost = sim.cost_paths[:, t + 1]
        margin = price - cost

        # ── Immediate cashflows ──
        # If operating this step
        rev = price * production_per_step
        roy = rev * royalty_rate
        op_cost = cost * production_per_step
        pretax = rev - roy - op_cost
        tax = np.maximum(pretax * tax_rate, 0)
        cf_operate = pretax - tax

        # If shut this step
        cf_shut = -care_maint * dt

        # If abandoning
        cf_abandon = -abandon_cost * dt

        # ── Continuation values via LSMC regression ──
        # State variables for regression
        X = np.column_stack([
            price / AISC,                          # Normalized price
            (price / AISC) ** 2,
            margin / AISC,
            cost / AISC,
        ])
        if basis_degree >= 3:
            X = np.column_stack([X, (price / AISC) ** 3])

        # Regress continuation value for OPERATING state
        try:
            mask_op = np.isfinite(V_operate) & (V_operate != 0)
            if mask_op.sum() > 50:
                coeffs_op = np.linalg.lstsq(X[mask_op], V_operate[mask_op], rcond=None)[0]
                cont_operate = X @ coeffs_op
            else:
                cont_operate = V_operate
        except np.linalg.LinAlgError:
            cont_operate = V_operate

        # Regress continuation value for SHUT state
        try:
            mask_sh = np.isfinite(V_shut) & (V_shut != 0)
            if mask_sh.sum() > 50:
                coeffs_sh = np.linalg.lstsq(X[mask_sh], V_shut[mask_sh], rcond=None)[0]
                cont_shut = X @ coeffs_sh
            else:
                cont_shut = V_shut
        except np.linalg.LinAlgError:
            cont_shut = V_shut

        # ── Optimal decisions ──
        # Ensure all values are 1-D arrays of same shape
        n = sim.n_paths

        # If currently OPERATING: continue, shut down, or abandon?
        val_continue = np.asarray(cf_operate + one_step_df * cont_operate).ravel()
        val_shutdown = np.asarray(cf_operate - shutdown_cost * dt + one_step_df * cont_shut).ravel()
        val_abandon_from_op = np.full(n, cf_abandon) if np.isscalar(cf_abandon) \
            else np.asarray(cf_abandon).ravel()

        choices_op = np.stack([val_continue, val_shutdown, val_abandon_from_op], axis=0)
        best_op = choices_op.argmax(axis=0)
        V_operate_new = choices_op[best_op, np.arange(n)]

        # If currently SHUT: stay shut, restart, or abandon?
        val_stay_shut = np.asarray(cf_shut + one_step_df * cont_shut).ravel()
        val_restart = np.asarray(cf_shut - restart_cost * dt + one_step_df * cont_operate).ravel()
        val_abandon_from_shut = np.full(n, cf_abandon) if np.isscalar(cf_abandon) \
            else np.asarray(cf_abandon).ravel()

        choices_sh = np.stack([val_stay_shut, val_restart, val_abandon_from_shut], axis=0)
        best_sh = choices_sh.argmax(axis=0)
        V_shut_new = choices_sh[best_sh, np.arange(n)]

        V_operate = V_operate_new
        V_shut = V_shut_new

        # Record decisions (assuming starts operating)
        optimal_decisions[:, t] = best_op  # 0=continue, 1=shutdown, 2=abandon

    # Mine starts in operating state
    mine_value_per_path = V_operate
    expected_value = mine_value_per_path.mean()

    # Forward simulation with optimal policy for cashflow profile
    state = np.ones(sim.n_paths, dtype=int)  # Start operating
    realized_cf = np.zeros((sim.n_paths, n_steps))

    for t in range(n_steps):
        price = sim.price_paths[:, t + 1]
        cost = sim.cost_paths[:, t + 1]

        rev = price * production_per_step
        roy = rev * royalty_rate
        op_cost = cost * production_per_step
        pretax = rev - roy - op_cost
        tax = np.maximum(pretax * tax_rate, 0)
        cf_op = pretax - tax

        operating = state == 1
        shut = state == 0

        # Apply optimal decisions
        decision = optimal_decisions[:, t]

        # Operating paths
        continuing = operating & (decision == 0)
        shutting_down = operating & (decision == 1)
        abandoning_op = operating & (decision == 2)

        realized_cf[continuing, t] = cf_op[continuing]
        realized_cf[shutting_down, t] = cf_op[shutting_down] - shutdown_cost * dt
        state[shutting_down] = 0
        state[abandoning_op] = -1
        realized_cf[abandoning_op, t] = -abandon_cost * dt

        # Shut paths
        staying = shut & (decision == 0)
        restarting = shut & (decision == 1)

        realized_cf[staying, t] = -care_maint * dt
        realized_cf[restarting, t] = -care_maint * dt - restart_cost * dt
        state[restarting] = 1

    # Annual aggregate
    n_years = MINE_LIFE_YEARS
    annual_cf = np.zeros((sim.n_paths, n_years))
    for y in range(n_years):
        s, e = y * N_STEPS_PER_YEAR, (y + 1) * N_STEPS_PER_YEAR
        if e <= n_steps:
            annual_cf[:, y] = realized_cf[:, s:e].sum(axis=1)

    total_reserves = production_kt * n_years * 1000

    return ValuationResult(
        method="lsmc",
        value=expected_value,
        value_per_tonne=expected_value / total_reserves,
        annual_cashflows=annual_cf.mean(axis=0),
        optionality_premium=0.0,
        optionality_premium_pct=0.0,
        details={
            "npv_per_path": mine_value_per_path,
            "npv_std": mine_value_per_path.std(),
            "npv_5th": np.percentile(mine_value_per_path, 5),
            "npv_95th": np.percentile(mine_value_per_path, 95),
            "prob_negative": (mine_value_per_path < 0).mean(),
            "optimal_decisions": optimal_decisions,
        },
    )


def run_all_valuations(sim: SimulatedPaths) -> dict[str, ValuationResult]:
    """Run all three valuation methods and compute optionality premiums."""
    print("\n── Running Valuations ──\n")

    npv = compute_static_npv(sim)
    print(f"  Static NPV:     ${npv.value / 1e6:,.0f}M  "
          f"(${npv.value_per_tonne:,.0f}/t reserves)")

    simple = compute_simple_option(sim)
    simple.optionality_premium = simple.value - npv.value
    simple.optionality_premium_pct = simple.optionality_premium / abs(npv.value) * 100
    print(f"  Simple Option:  ${simple.value / 1e6:,.0f}M  "
          f"(+{simple.optionality_premium_pct:.1f}% vs NPV)")

    lsmc = compute_lsmc_option(sim)
    lsmc.optionality_premium = lsmc.value - npv.value
    lsmc.optionality_premium_pct = lsmc.optionality_premium / abs(npv.value) * 100
    print(f"  LSMC Option:    ${lsmc.value / 1e6:,.0f}M  "
          f"(+{lsmc.optionality_premium_pct:.1f}% vs NPV)")

    print(f"\n  Optionality premium (LSMC): ${lsmc.optionality_premium / 1e6:,.0f}M "
          f"({lsmc.optionality_premium_pct:.1f}%)")
    print(f"  Prob of negative NPV (static): {npv.details['prob_negative']:.1%}")
    print(f"  Prob of negative NPV (LSMC):   {lsmc.details['prob_negative']:.1%}")

    return {"static_npv": npv, "simple_option": simple, "lsmc": lsmc}
