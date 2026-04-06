"""
Hedge Book Visualizations

Charts for the hedge book simulator:
1. Forward curve plot
2. Collar payoff diagram
3. Strategy P&L comparison
4. Effective price over time
5. Scenario analysis grouped bars
6. Hedge effectiveness scatter
7. Monte Carlo VaR distribution
8. Hedge ratio by tenor
"""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from config import REPORT_DIR, FIG_WIDTH, FIG_HEIGHT, DPI, CASH_COST_PER_MT


def _savefig(fig, name: str, report_dir: str = REPORT_DIR):
    path = os.path.join(report_dir, f"{name}.png")
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [plot] Saved {path}")


def plot_forward_curve(curve, save: bool = True):
    """Forward curve with spot anchor and contango/backwardation label."""
    fig, ax = plt.subplots(figsize=(FIG_WIDTH, FIG_HEIGHT * 0.6))

    ax.plot(curve.tenors_months, curve.forward_prices, "b-o", markersize=4,
            label="Forward curve")
    ax.axhline(curve.spot, color="red", linestyle="--", alpha=0.7,
               label=f"Spot: ${curve.spot:,.0f}/t")

    # Mark observed futures if any
    for tenor, price in curve.futures_prices.items():
        ax.plot(tenor, price, "rs", markersize=10, zorder=5)

    ax.set_xlabel("Tenor (months)")
    ax.set_ylabel("Price ($/tonne)")
    ax.set_title(f"Copper Forward Curve — {curve.observation_date:%Y-%m-%d} "
                 f"({curve.contango_backwardation.upper()})")
    ax.legend()
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax.grid(True, alpha=0.3)

    if save:
        _savefig(fig, "forward_curve")
    return fig


def plot_collar_payoff(K_put: float, K_call: float, F: float,
                       premium: float = 0.0, save: bool = True):
    """Collar payoff diagram at expiry."""
    fig, ax = plt.subplots(figsize=(FIG_WIDTH, FIG_HEIGHT * 0.6))

    prices = np.linspace(F * 0.6, F * 1.4, 200)

    # Unhedged: sell at spot
    unhedged = prices

    # Collar effective price: capped between floor and cap
    collar_price = np.clip(prices, K_put, K_call) - premium

    ax.plot(prices, unhedged, "k--", alpha=0.5, label="Unhedged (spot)")
    ax.plot(prices, collar_price, "b-", linewidth=2, label="Collar effective price")
    ax.axhline(CASH_COST_PER_MT, color="red", linestyle=":", alpha=0.7,
               label=f"Cash cost: ${CASH_COST_PER_MT:,.0f}/t")

    ax.axvline(K_put, color="green", linestyle=":", alpha=0.5)
    ax.axvline(K_call, color="orange", linestyle=":", alpha=0.5)
    ax.text(K_put, ax.get_ylim()[0], f" Floor\n ${K_put:,.0f}",
            ha="center", va="bottom", fontsize=9, color="green")
    ax.text(K_call, ax.get_ylim()[0], f" Cap\n ${K_call:,.0f}",
            ha="center", va="bottom", fontsize=9, color="orange")

    ax.fill_between(prices, collar_price, CASH_COST_PER_MT,
                    where=collar_price > CASH_COST_PER_MT,
                    alpha=0.1, color="green", label="Positive margin")
    ax.fill_between(prices, collar_price, CASH_COST_PER_MT,
                    where=collar_price < CASH_COST_PER_MT,
                    alpha=0.1, color="red", label="Negative margin")

    ax.set_xlabel("Copper Spot Price at Expiry ($/tonne)")
    ax.set_ylabel("Effective Selling Price ($/tonne)")
    ax.set_title("Producer Collar Payoff — Zero-Cost")
    ax.legend(loc="upper left")
    ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax.grid(True, alpha=0.3)

    if save:
        _savefig(fig, "collar_payoff")
    return fig


def plot_effective_price(mtm_results: dict, save: bool = True):
    """Effective selling price over time for all strategies."""
    fig, ax = plt.subplots(figsize=(FIG_WIDTH, FIG_HEIGHT))

    for name, mtm in mtm_results.items():
        eff = mtm.effective_price.dropna()
        ax.plot(eff.index, eff.values, label=name, linewidth=1.5)

    ax.axhline(CASH_COST_PER_MT, color="red", linestyle="--", alpha=0.7,
               label=f"AISC: ${CASH_COST_PER_MT:,.0f}/t")

    ax.set_xlabel("Date")
    ax.set_ylabel("Effective Price ($/tonne)")
    ax.set_title("Effective Selling Price by Hedge Strategy")
    ax.legend()
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax.grid(True, alpha=0.3)

    if save:
        _savefig(fig, "effective_price")
    return fig


def plot_pnl_waterfall(mtm, strategy_name: str, save: bool = True):
    """Waterfall: physical revenue +/- hedge P&L = hedged revenue."""
    fig, ax = plt.subplots(figsize=(FIG_WIDTH, FIG_HEIGHT * 0.7))

    phys = mtm.physical_revenue.sum()
    hedge = mtm.total_hedge_pnl.iloc[-1]
    total = phys + hedge

    categories = ["Physical\nRevenue", "Hedge\nP&L", "Hedged\nRevenue"]
    values = [phys, hedge, total]
    colors = ["steelblue", "green" if hedge >= 0 else "salmon", "navy"]

    # Waterfall logic
    bottoms = [0, phys, 0]
    heights = [phys, hedge, total]

    bars = ax.bar(categories, heights, bottom=bottoms, color=colors,
                  edgecolor="black", linewidth=0.5)

    for bar, val in zip(bars, values):
        y = bar.get_y() + bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, y,
                f"${val / 1e6:,.1f}M", ha="center", va="bottom", fontweight="bold")

    ax.set_ylabel("Revenue ($)")
    ax.set_title(f"Revenue Waterfall — {strategy_name}")
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax.grid(True, alpha=0.3, axis="y")

    if save:
        _savefig(fig, f"waterfall_{strategy_name.lower().replace(' ', '_')}")
    return fig


def plot_scenario_comparison(scenario_df: pd.DataFrame, save: bool = True):
    """Grouped bar chart: effective price by strategy across scenarios."""
    fig, ax = plt.subplots(figsize=(FIG_WIDTH, FIG_HEIGHT))

    # Extract effective price columns
    eff_cols = [c for c in scenario_df.columns if c.endswith("_eff_price")]
    labels = [c.replace("_eff_price", "") for c in eff_cols]

    x = np.arange(len(scenario_df))
    width = 0.8 / len(eff_cols)

    for i, (col, label) in enumerate(zip(eff_cols, labels)):
        offset = (i - len(eff_cols) / 2 + 0.5) * width
        ax.bar(x + offset, scenario_df[col], width, label=label, alpha=0.85)

    ax.axhline(CASH_COST_PER_MT, color="red", linestyle="--", alpha=0.7,
               label=f"AISC: ${CASH_COST_PER_MT:,.0f}/t")

    ax.set_xticks(x)
    ax.set_xticklabels(scenario_df.index, rotation=30, ha="right")
    ax.set_ylabel("Effective Price ($/tonne)")
    ax.set_title("Scenario Analysis — Effective Selling Price by Strategy")
    ax.legend(loc="upper right")
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax.grid(True, alpha=0.3, axis="y")

    if save:
        _savefig(fig, "scenario_comparison")
    return fig


def plot_effectiveness_scatter(hedge_changes: pd.Series, underlying_changes: pd.Series,
                               regression_result, strategy_name: str = "",
                               save: bool = True):
    """Scatter: hedge P&L changes vs underlying changes with regression line."""
    fig, ax = plt.subplots(figsize=(FIG_WIDTH * 0.7, FIG_HEIGHT * 0.7))

    ax.scatter(underlying_changes, hedge_changes, alpha=0.3, s=10, color="steelblue")

    if regression_result.slope is not None:
        x_range = np.array([underlying_changes.min(), underlying_changes.max()])
        y_fit = regression_result.intercept + regression_result.slope * x_range
        ax.plot(x_range, y_fit, "r-", linewidth=2,
                label=f"OLS: slope={regression_result.slope:.3f}, "
                      f"R²={regression_result.metric_value:.3f}")

    ax.axhline(0, color="gray", linewidth=0.5)
    ax.axvline(0, color="gray", linewidth=0.5)

    ax.set_xlabel("Underlying P&L Change ($)")
    ax.set_ylabel("Hedge P&L Change ($)")
    status = "EFFECTIVE" if regression_result.is_effective else "NOT EFFECTIVE"
    ax.set_title(f"Hedge Effectiveness — {strategy_name} [{status}]")
    ax.legend()
    ax.grid(True, alpha=0.3)

    if save:
        _savefig(fig, f"effectiveness_{strategy_name.lower().replace(' ', '_')}")
    return fig


def plot_monte_carlo(var_results: dict, save: bool = True):
    """Histogram of simulated margins with VaR/CVaR lines."""
    fig, axes = plt.subplots(1, 2, figsize=(FIG_WIDTH, FIG_HEIGHT * 0.7))

    for ax, key, title in [
        (axes[0], "margin_distribution", f"Hedged — {var_results['strategy']}"),
        (axes[1], "unhedged_distribution", "Unhedged"),
    ]:
        data = var_results[key] / 1e6  # Convert to millions
        ax.hist(data, bins=80, alpha=0.7, color="steelblue", edgecolor="none")

        if key == "margin_distribution":
            var_line = var_results["hedged_var"] / 1e6
            cvar_line = var_results["hedged_cvar"] / 1e6
        else:
            var_line = var_results["unhedged_var"] / 1e6
            cvar_line = var_results["unhedged_cvar"] / 1e6

        ax.axvline(var_line, color="orange", linewidth=2,
                   label=f"VaR {var_results['confidence']:.0%}: ${var_line:.1f}M")
        ax.axvline(cvar_line, color="red", linewidth=2,
                   label=f"CVaR: ${cvar_line:.1f}M")
        ax.axvline(0, color="gray", linewidth=0.5)

        ax.set_xlabel("Operating Margin ($M)")
        ax.set_ylabel("Frequency")
        ax.set_title(title)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.suptitle(f"Monte Carlo VaR — {var_results['n_paths']:,} paths, "
                 f"{var_results['horizon_months']}M horizon",
                 fontweight="bold", y=1.02)
    plt.tight_layout()

    if save:
        _savefig(fig, "monte_carlo_var")
    return fig


def plot_hedge_ratio_by_tenor(hedge_books: dict, save: bool = True):
    """Bar chart showing hedge ratio by tenor month for each strategy."""
    fig, ax = plt.subplots(figsize=(FIG_WIDTH, FIG_HEIGHT * 0.6))

    from config import MONTHLY_PRODUCTION_MT
    max_month = 12

    for name, book in hedge_books.items():
        ratios = np.zeros(max_month)
        for pos in book.positions:
            m = pos.delivery_month - 1
            if m < max_month:
                ratios[m] = pos.quantity_mt / MONTHLY_PRODUCTION_MT

        ax.plot(range(1, max_month + 1), ratios, "-o", label=name, markersize=5)

    ax.set_xlabel("Delivery Month")
    ax.set_ylabel("Hedge Ratio")
    ax.set_title("Hedge Coverage by Tenor Month")
    ax.set_xticks(range(1, max_month + 1))
    ax.set_ylim(0, 1.0)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.legend()
    ax.grid(True, alpha=0.3)

    if save:
        _savefig(fig, "hedge_ratio_by_tenor")
    return fig


def generate_all_charts(
    curve, hedge_books: dict, mtm_results: dict,
    scenario_df: pd.DataFrame, var_results: dict,
    effectiveness_results: dict = None,
):
    """Generate all charts."""
    print("\n── Generating Charts ──")
    plot_forward_curve(curve)
    plot_hedge_ratio_by_tenor(hedge_books)
    plot_effective_price(mtm_results)
    plot_scenario_comparison(scenario_df)
    plot_monte_carlo(var_results)

    # Collar payoff from first collar position
    if "collar" in hedge_books:
        pos = hedge_books["collar"].positions[0]
        plot_collar_payoff(pos.strike_put, pos.strike_call, pos.entry_price,
                           pos.premium_paid)

    # Waterfall for each strategy
    for name, mtm in mtm_results.items():
        plot_pnl_waterfall(mtm, name)

    print(f"  All charts saved to {REPORT_DIR}/")
