"""
IFRS 9 Hedge Effectiveness Testing

Under IFRS 9 (and similar US GAAP ASC 815), a hedge must be "highly effective"
to qualify for hedge accounting. Two standard tests:

1. Dollar Offset Method:
   ratio = |cumulative hedge gain/loss| / |cumulative underlying gain/loss|
   Effective if ratio in [0.80, 1.25]

2. Regression Method:
   OLS: hedge_change = alpha + beta * underlying_change
   Effective if: R^2 >= 0.80, slope in [0.80, 1.25], F-stat significant

Why this matters: Without hedge accounting, hedge gains/losses hit the income
statement immediately, creating P&L volatility even though the economic hedge
is working. Mining companies need this qualification.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from config import (
    DOLLAR_OFFSET_LOW, DOLLAR_OFFSET_HIGH,
    REGRESSION_R2_MIN, REGRESSION_SLOPE_LOW, REGRESSION_SLOPE_HIGH,
    MONTHLY_PRODUCTION_MT,
)
from mtm import MTMResult


@dataclass
class EffectivenessResult:
    method: str                         # "dollar_offset" or "regression"
    is_effective: bool
    metric_value: float                 # Ratio or R-squared
    slope: float = None
    intercept: float = None
    f_stat: float = None
    f_pvalue: float = None
    n_observations: int = 0
    details: dict = field(default_factory=dict)


def dollar_offset_test(
    hedge_pnl: pd.Series,
    underlying_pnl: pd.Series,
    low: float = DOLLAR_OFFSET_LOW,
    high: float = DOLLAR_OFFSET_HIGH,
    method: str = "cumulative",
) -> EffectivenessResult:
    """Dollar offset hedge effectiveness test.

    Args:
        hedge_pnl: Hedge instrument P&L changes
        underlying_pnl: Hedged item (physical exposure) P&L changes
        method: "cumulative" (sum of all periods) or "period" (each period)
    """
    # Align and drop NaN
    combined = pd.concat([hedge_pnl, underlying_pnl], axis=1).dropna()
    if combined.empty or len(combined) < 2:
        return EffectivenessResult(
            method="dollar_offset", is_effective=False,
            metric_value=np.nan, n_observations=0,
            details={"threshold_low": low, "threshold_high": high,
                     "test_method": method, "ratio_timeseries": None},
        )

    h = combined.iloc[:, 0]
    u = combined.iloc[:, 1]

    if method == "cumulative":
        cum_h = h.cumsum()
        cum_u = u.cumsum()
        # Avoid division by zero
        denom = cum_u.abs()
        valid = denom > 0
        ratios = (cum_h.abs() / denom).where(valid)
        ratio = ratios.iloc[-1] if not ratios.dropna().empty else np.nan
    else:
        # Period-by-period
        valid = u.abs() > 0
        ratios = (h.abs() / u.abs()).where(valid)
        ratio = ratios.median()

    is_eff = low <= ratio <= high if not np.isnan(ratio) else False

    return EffectivenessResult(
        method="dollar_offset",
        is_effective=is_eff,
        metric_value=ratio,
        n_observations=len(combined),
        details={
            "threshold_low": low,
            "threshold_high": high,
            "test_method": method,
            "ratio_timeseries": ratios if method == "cumulative" else None,
        },
    )


def regression_test(
    hedge_pnl: pd.Series,
    underlying_pnl: pd.Series,
    r2_min: float = REGRESSION_R2_MIN,
    slope_low: float = REGRESSION_SLOPE_LOW,
    slope_high: float = REGRESSION_SLOPE_HIGH,
) -> EffectivenessResult:
    """Regression-based hedge effectiveness test.

    OLS: hedge_change = alpha + beta * underlying_change
    For a perfect hedge: alpha=0, beta=-1 (negative because producer hedge
    gains when underlying falls).

    We test |beta| since the sign is expected to be negative.
    """
    combined = pd.concat([hedge_pnl, underlying_pnl], axis=1).dropna()
    if len(combined) < 10:
        return EffectivenessResult(
            method="regression", is_effective=False,
            metric_value=np.nan, n_observations=len(combined),
            details={"r2_threshold": r2_min, "slope_range": (slope_low, slope_high),
                     "abs_slope": np.nan},
        )

    h = combined.iloc[:, 0].values
    u = combined.iloc[:, 1].values

    # OLS regression
    slope, intercept, r_value, p_value, std_err = sp_stats.linregress(u, h)
    r2 = r_value ** 2

    # F-statistic (for simple regression, F = t^2)
    n = len(u)
    t_stat = slope / (std_err + 1e-10)
    f_stat = t_stat ** 2
    f_pvalue = sp_stats.f.sf(f_stat, 1, n - 2)

    abs_slope = abs(slope)
    is_eff = (r2 >= r2_min and slope_low <= abs_slope <= slope_high
              and f_pvalue < 0.05)

    return EffectivenessResult(
        method="regression",
        is_effective=is_eff,
        metric_value=r2,
        slope=slope,
        intercept=intercept,
        f_stat=f_stat,
        f_pvalue=f_pvalue,
        n_observations=n,
        details={
            "r2_threshold": r2_min,
            "slope_range": (slope_low, slope_high),
            "abs_slope": abs_slope,
            "t_stat": t_stat,
            "p_value": p_value,
            "std_err": std_err,
        },
    )


def run_effectiveness_tests(
    mtm: MTMResult,
    price_history: pd.Series,
    monthly_production: float = MONTHLY_PRODUCTION_MT,
) -> dict[str, EffectivenessResult]:
    """Run both effectiveness tests on a hedge book's MTM results.

    Args:
        mtm: MTMResult from compute_daily_mtm
        price_history: Copper spot price series ($/tonne)
    """
    # Use per-tonne changes for proper scaling
    # Hedge P&L per tonne (normalized by total hedged amount)
    total_hedged = mtm.total_hedge_pnl.iloc[0]  # Need hedged_mt from caller
    # Approximate: use effective_price changes which are already per-tonne
    hedge_price_changes = mtm.effective_price.diff().dropna()

    # Underlying price changes (per tonne)
    underlying_price_changes = price_history.diff().dropna()

    # Align indices
    common_idx = hedge_price_changes.index.intersection(underlying_price_changes.index)
    h = hedge_price_changes.loc[common_idx]
    u = underlying_price_changes.loc[common_idx]

    # For producer hedge: hedge gains when price falls, so hedge_change ~ -underlying_change
    return {
        "dollar_offset": dollar_offset_test(h - u, -u),
        "regression": regression_test(h - u, -u),
    }


def format_effectiveness_report(
    results: dict[str, EffectivenessResult],
    strategy_name: str = "",
) -> str:
    """Format results as a readable report."""
    lines = [
        f"{'=' * 60}",
        f"  HEDGE EFFECTIVENESS REPORT — {strategy_name}",
        f"{'=' * 60}",
        "",
    ]

    for method_name, res in results.items():
        status = "PASS" if res.is_effective else "FAIL"
        lines.append(f"  [{status}] {res.method.upper().replace('_', ' ')} TEST")
        lines.append(f"  {'─' * 40}")

        if res.method == "dollar_offset":
            lines.append(f"  Ratio:       {res.metric_value:.4f}")
            lines.append(f"  Threshold:   [{res.details['threshold_low']:.2f}, "
                         f"{res.details['threshold_high']:.2f}]")
        else:
            lines.append(f"  R-squared:   {res.metric_value:.4f}  "
                         f"(min: {res.details['r2_threshold']:.2f})")
            lines.append(f"  Slope:       {res.slope:.4f}  |slope|={res.details['abs_slope']:.4f}")
            lines.append(f"  Slope range: [{res.details['slope_range'][0]:.2f}, "
                         f"{res.details['slope_range'][1]:.2f}]")
            lines.append(f"  F-stat:      {res.f_stat:.2f}  (p={res.f_pvalue:.4f})")
            lines.append(f"  Intercept:   {res.intercept:.2f}")

        lines.append(f"  Observations: {res.n_observations}")
        lines.append("")

    overall = all(r.is_effective for r in results.values())
    lines.append(f"  OVERALL: {'EFFECTIVE' if overall else 'NOT EFFECTIVE'}")
    lines.append(f"  Qualifies for hedge accounting: {'Yes' if overall else 'No'}")
    lines.append(f"{'=' * 60}")

    return "\n".join(lines)
