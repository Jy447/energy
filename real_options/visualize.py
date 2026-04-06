"""Real Options Visualizations."""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from config import REPORT_DIR, FIG_WIDTH, FIG_HEIGHT, DPI, AISC


def _savefig(fig, name):
    path = os.path.join(REPORT_DIR, f"ro_{name}.png")
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [plot] Saved {path}")


def plot_price_paths(sim, n_show=50, save=True):
    """Sample price paths with cost overlay."""
    fig, ax = plt.subplots(figsize=(FIG_WIDTH, FIG_HEIGHT * 0.7))
    for i in range(min(n_show, sim.n_paths)):
        ax.plot(sim.time_grid, sim.price_paths[i], alpha=0.15, color="steelblue", linewidth=0.5)
    ax.plot(sim.time_grid, sim.price_paths.mean(axis=0), "b-", linewidth=2, label="Mean Price")
    ax.plot(sim.time_grid, sim.cost_paths.mean(axis=0), "r--", linewidth=2, label="Mean Cost (AISC)")
    ax.axhline(AISC, color="darkred", linestyle=":", alpha=0.5, label=f"AISC: ${AISC:,}/t")
    ax.fill_between(sim.time_grid,
                    np.percentile(sim.price_paths, 5, axis=0),
                    np.percentile(sim.price_paths, 95, axis=0),
                    alpha=0.1, color="blue", label="5th-95th percentile")
    ax.set_xlabel("Years"); ax.set_ylabel("$/tonne")
    ax.set_title("Simulated Copper Price Paths (GBM + Mean Reversion)")
    ax.legend(); ax.grid(True, alpha=0.3)
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    if save: _savefig(fig, "price_paths")
    return fig


def plot_valuation_comparison(results, save=True):
    """Bar chart comparing three valuation methods."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FIG_WIDTH, FIG_HEIGHT * 0.6))

    methods = list(results.keys())
    values = [results[m].value / 1e6 for m in methods]
    labels = ["Static NPV", "Simple Option", "LSMC Option"]
    colors = ["gray", "steelblue", "navy"]

    ax1.bar(labels, values, color=colors, edgecolor="black", linewidth=0.5)
    for i, v in enumerate(values):
        ax1.text(i, v + max(values) * 0.02, f"${v:,.0f}M", ha="center", fontweight="bold")
    ax1.set_ylabel("Mine Value ($M)")
    ax1.set_title("Valuation Comparison")
    ax1.grid(True, alpha=0.3, axis="y")

    # NPV distribution
    for m, label, color in zip(methods, labels, colors):
        data = results[m].details["npv_per_path"] / 1e6
        ax2.hist(data, bins=80, alpha=0.5, color=color, label=label, density=True)
    ax2.axvline(0, color="red", linewidth=1, linestyle="--")
    ax2.set_xlabel("Mine Value ($M)"); ax2.set_ylabel("Density")
    ax2.set_title("Value Distribution"); ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    if save: _savefig(fig, "valuation_comparison")
    return fig


def plot_annual_cashflows(results, save=True):
    """Annual expected cashflows by method."""
    fig, ax = plt.subplots(figsize=(FIG_WIDTH, FIG_HEIGHT * 0.6))
    years = np.arange(1, len(results["static_npv"].annual_cashflows) + 1)
    for m, label, color in [("static_npv", "Static NPV", "gray"),
                             ("simple_option", "Simple Option", "steelblue"),
                             ("lsmc", "LSMC Option", "navy")]:
        ax.plot(years, results[m].annual_cashflows / 1e6, "-o", markersize=4,
                color=color, label=label, linewidth=1.5)
    ax.axhline(0, color="red", linewidth=0.5, linestyle="--")
    ax.set_xlabel("Year"); ax.set_ylabel("Expected Cashflow ($M)")
    ax.set_title("Annual Expected Cashflow Profile")
    ax.legend(); ax.grid(True, alpha=0.3)
    if save: _savefig(fig, "annual_cashflows")
    return fig


def plot_sensitivity(sensitivities, save=True):
    """Sensitivity analysis charts."""
    fig, axes = plt.subplots(1, 3, figsize=(FIG_WIDTH * 1.2, FIG_HEIGHT * 0.6))

    # Vol sensitivity
    ax = axes[0]
    df = sensitivities["volatility"]
    ax.plot(df["volatility"] * 100, df["npv"] / 1e6, "r--", label="Static NPV")
    ax.plot(df["volatility"] * 100, df["lsmc_value"] / 1e6, "b-o", label="LSMC Value")
    ax.fill_between(df["volatility"] * 100, df["npv"] / 1e6, df["lsmc_value"] / 1e6,
                    alpha=0.2, color="blue", label="Option Premium")
    ax.set_xlabel("Volatility (%)"); ax.set_ylabel("Value ($M)")
    ax.set_title("Vol Sensitivity"); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # Spot price sensitivity
    ax = axes[1]
    df = sensitivities["spot_price"]
    ax.plot(df["spot_price"], df["npv"] / 1e6, "r--", label="Static NPV")
    ax.plot(df["spot_price"], df["lsmc_value"] / 1e6, "b-o", label="LSMC Value")
    ax.fill_between(df["spot_price"], df["npv"] / 1e6, df["lsmc_value"] / 1e6,
                    alpha=0.2, color="blue")
    ax.axvline(AISC, color="darkred", linestyle=":", alpha=0.5, label=f"AISC: ${AISC:,}")
    ax.set_xlabel("Spot Price ($/t)"); ax.set_title("Spot Price Sensitivity")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))

    # Switching cost sensitivity
    ax = axes[2]
    df = sensitivities["switching_costs"]
    ax.plot(df["cost_multiplier"], df["premium"] / 1e6, "b-o", linewidth=2)
    ax.set_xlabel("Switching Cost Multiplier"); ax.set_ylabel("Option Premium ($M)")
    ax.set_title("Switching Cost Impact"); ax.grid(True, alpha=0.3)

    plt.suptitle("Real Options Sensitivity Analysis", fontweight="bold", y=1.02)
    plt.tight_layout()
    if save: _savefig(fig, "sensitivity")
    return fig


def generate_all_charts(sim, results, sensitivities=None):
    print("\n── Generating Real Options Charts ──\n")
    plot_price_paths(sim)
    plot_valuation_comparison(results)
    plot_annual_cashflows(results)
    if sensitivities:
        plot_sensitivity(sensitivities)
    print(f"  All charts saved to {REPORT_DIR}/")
