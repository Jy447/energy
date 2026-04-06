"""
S/D Balance Sheet Visualizations

1. Stacked area: supply components vs demand
2. Balance bar chart with price overlay
3. Sankey diagram: industry chain flow (plotly)
4. Inventory vs cumulative balance (tracking error)
5. China trade flows
6. TC/RC vs smelter utilization
7. Annual balance table
"""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import FancyArrowPatch

from config import REPORT_DIR, FIG_WIDTH, FIG_HEIGHT, DPI


def _savefig(fig, name: str, report_dir: str = REPORT_DIR):
    path = os.path.join(report_dir, f"sd_{name}.png")
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [plot] Saved {path}")


def plot_supply_demand(bs, save: bool = True):
    """Stacked area: supply components vs demand line."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(FIG_WIDTH, FIG_HEIGHT * 1.2),
                                    gridspec_kw={"height_ratios": [3, 1]},
                                    sharex=True)

    df = bs.monthly_df.dropna(subset=["total_supply_kt"])

    # Top: supply components stacked + demand line
    ax1.fill_between(df.index, 0, df["smelter_output_kt"],
                     alpha=0.7, label="Smelter Output", color="steelblue")
    ax1.fill_between(df.index, df["smelter_output_kt"],
                     df["smelter_output_kt"] + df["sxew_kt"],
                     alpha=0.7, label="SX-EW", color="lightblue")
    ax1.fill_between(df.index,
                     df["smelter_output_kt"] + df["sxew_kt"],
                     df["total_supply_kt"],
                     alpha=0.7, label="Scrap", color="orange")

    ax1.plot(df.index, df["total_demand_kt"], "r-", linewidth=2,
             label="Total Demand")

    ax1.set_ylabel("kt / month")
    ax1.set_title("Copper Supply & Demand Balance")
    ax1.legend(loc="upper left")
    ax1.grid(True, alpha=0.3)

    # Bottom: balance bars
    balance = df["balance_kt"]
    colors = ["green" if b >= 0 else "red" for b in balance]
    ax2.bar(df.index, balance, width=25, color=colors, alpha=0.7)
    ax2.axhline(0, color="black", linewidth=0.5)
    ax2.set_ylabel("Balance (kt)")
    ax2.set_xlabel("Date")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    if save:
        _savefig(fig, "supply_demand")
    return fig


def plot_balance_vs_price(bs, save: bool = True):
    """Dual axis: cumulative balance vs copper price."""
    fig, ax1 = plt.subplots(figsize=(FIG_WIDTH, FIG_HEIGHT * 0.7))

    df = bs.monthly_df.dropna(subset=["cumulative_balance_kt", "copper_price_mt"])

    color1 = "steelblue"
    ax1.fill_between(df.index, 0, df["cumulative_balance_kt"],
                     alpha=0.3, color=color1)
    ax1.plot(df.index, df["cumulative_balance_kt"], color=color1, linewidth=1.5,
             label="Cumulative Balance")
    ax1.set_ylabel("Cumulative Balance (kt)", color=color1)
    ax1.tick_params(axis="y", labelcolor=color1)

    ax2 = ax1.twinx()
    color2 = "red"
    ax2.plot(df.index, df["copper_price_mt"], color=color2, linewidth=2,
             label="Copper Price")
    ax2.set_ylabel("Copper Price ($/tonne)", color=color2)
    ax2.tick_params(axis="y", labelcolor=color2)
    ax2.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))

    ax1.set_title(f"Cumulative S/D Balance vs Copper Price "
                  f"(corr: {bs.balance_price_corr:.2f})")
    ax1.set_xlabel("Date")
    ax1.grid(True, alpha=0.3)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

    if save:
        _savefig(fig, "balance_vs_price")
    return fig


def plot_inventory_validation(bs, save: bool = True):
    """Validate: cumulative balance vs actual visible stocks."""
    fig, ax = plt.subplots(figsize=(FIG_WIDTH, FIG_HEIGHT * 0.7))

    df = bs.monthly_df.dropna(subset=["visible_stocks_kt"])

    ax.plot(df.index, df["visible_stocks_kt"], "b-", linewidth=2,
            label="Visible Stocks (LME+SHFE+COMEX)")

    # Normalize cumulative balance to same scale as stocks
    cum_bal = df["cumulative_balance_kt"]
    if not cum_bal.empty:
        offset = df["visible_stocks_kt"].iloc[0] - cum_bal.iloc[0]
        ax.plot(df.index, cum_bal + offset, "r--", linewidth=1.5, alpha=0.7,
                label="Implied Stock Change (from S/D)")

    ax.set_ylabel("Stocks (kt)")
    ax.set_xlabel("Date")
    ax.set_title("Inventory Validation: Visible Stocks vs Implied S/D Balance")
    ax.legend()
    ax.grid(True, alpha=0.3)

    if save:
        _savefig(fig, "inventory_validation")
    return fig


def plot_china_trade(data, save: bool = True):
    """China copper import/export flows."""
    fig, ax = plt.subplots(figsize=(FIG_WIDTH, FIG_HEIGHT * 0.6))

    df = data.df.dropna(subset=["china_net_imports_kt"])

    ax.bar(df.index, df["china_net_imports_kt"] if "china_net_imports_kt" in df.columns
           else data.china_net_imports_kt.reindex(df.index),
           width=25, color="steelblue", alpha=0.7, label="Net Imports")

    # 12-month rolling average
    net = data.china_net_imports_kt.reindex(df.index)
    ma12 = net.rolling(12).mean()
    ax.plot(df.index, ma12, "r-", linewidth=2, label="12M Rolling Avg")

    ax.set_ylabel("kt / month")
    ax.set_xlabel("Date")
    ax.set_title("China Copper Net Imports (Imports - Exports)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    if save:
        _savefig(fig, "china_trade")
    return fig


def plot_tcrc_utilization(chain, save: bool = True):
    """TC/RC vs smelter utilization — shows concentrate market tightness."""
    fig, ax1 = plt.subplots(figsize=(FIG_WIDTH, FIG_HEIGHT * 0.6))

    tcrc = chain.tcrc_indicator.dropna()
    util = chain.smelter_utilization.reindex(tcrc.index).dropna()
    common = tcrc.index.intersection(util.index)

    ax1.plot(common, tcrc.loc[common], "b-", linewidth=2, label="TC Benchmark")
    ax1.set_ylabel("TC ($/tonne concentrate)", color="blue")
    ax1.tick_params(axis="y", labelcolor="blue")

    ax2 = ax1.twinx()
    ax2.plot(common, util.loc[common], "r-", linewidth=2, alpha=0.7,
             label="Smelter Utilization")
    ax2.set_ylabel("Smelter Utilization", color="red")
    ax2.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax2.tick_params(axis="y", labelcolor="red")

    ax1.set_title("TC/RC Benchmark vs Smelter Utilization\n"
                  "(Low TC = tight concentrate market)")
    ax1.set_xlabel("Date")
    ax1.grid(True, alpha=0.3)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")

    if save:
        _savefig(fig, "tcrc_utilization")
    return fig


def plot_industry_chain_flow(chain, year: int = 2024, save: bool = True):
    """Simplified Sankey-style flow diagram using matplotlib arrows."""
    fig, ax = plt.subplots(figsize=(FIG_WIDTH, FIG_HEIGHT))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"Copper Industry Chain Flow ({year}, annualized kt)", fontsize=14)

    # Get annualized values
    mask = chain.mine_supply_kt.index.year == year
    mine = chain.mine_supply_kt[mask].mean() * 12
    conc = chain.concentrate_supply_kt[mask].mean() * 12
    sxew = chain.sxew_production_kt[mask].mean() * 12
    smelt = chain.smelter_output_kt[mask].mean() * 12
    scrap = chain.scrap_supply_kt[mask].mean() * 12
    total = chain.total_refined_supply_kt[mask].mean() * 12

    # Boxes
    boxes = [
        (1, 4.5, f"Mine\n{mine:,.0f} kt"),
        (3.5, 4.5, f"Concentrate\n{conc:,.0f} kt"),
        (3.5, 2, f"SX-EW\n{sxew:,.0f} kt"),
        (6, 4.5, f"Smelter\n{smelt:,.0f} kt"),
        (6, 2, f"Scrap\n{scrap:,.0f} kt"),
        (8.5, 3.5, f"Refined Cu\n{total:,.0f} kt"),
    ]

    for x, y, text in boxes:
        ax.add_patch(plt.Rectangle((x - 0.7, y - 0.5), 1.4, 1,
                                    facecolor="lightblue", edgecolor="black",
                                    linewidth=1.5, zorder=2))
        ax.text(x, y, text, ha="center", va="center", fontsize=9,
                fontweight="bold", zorder=3)

    # Arrows
    arrows = [
        (1.7, 4.5, 2.8, 4.5),    # Mine -> Concentrate
        (1.7, 4.3, 2.8, 2.2),    # Mine -> SX-EW
        (4.2, 4.5, 5.3, 4.5),    # Concentrate -> Smelter
        (6.7, 4.5, 7.8, 3.7),    # Smelter -> Refined
        (4.2, 2.0, 7.8, 3.3),    # SX-EW -> Refined
        (6.7, 2.0, 7.8, 3.3),    # Scrap -> Refined
    ]

    for x1, y1, x2, y2 in arrows:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", linewidth=2,
                                   color="steelblue"))

    if save:
        _savefig(fig, "industry_chain_flow")
    return fig


def generate_all_charts(bs, chain, data):
    """Generate all S/D balance sheet charts."""
    print("\n── Generating S/D Charts ──\n")
    plot_supply_demand(bs)
    plot_balance_vs_price(bs)
    plot_inventory_validation(bs)
    plot_china_trade(data)
    plot_tcrc_utilization(chain)
    plot_industry_chain_flow(chain)
    print(f"\n  All S/D charts saved to {REPORT_DIR}/")
