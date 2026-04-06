"""LME Warehouse & Spread Trading Visualizations."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from config import REPORT_DIR, FIG_WIDTH, FIG_HEIGHT, DPI


def _savefig(fig, name):
    path = os.path.join(REPORT_DIR, f"lme_{name}.png")
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [plot] Saved {path}")


def plot_inventory_overview(df, save=True):
    """LME inventory with warrant cancellations and price."""
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(FIG_WIDTH, FIG_HEIGHT * 1.3),
                                         sharex=True, gridspec_kw={"height_ratios": [2, 1, 1]})

    # Top: total stocks with on-warrant vs cancelled
    ax1.fill_between(df.index, 0, df["on_warrant_kt"], alpha=0.7,
                     color="steelblue", label="On Warrant")
    ax1.fill_between(df.index, df["on_warrant_kt"], df["total_stocks_kt"],
                     alpha=0.7, color="red", label="Cancelled Warrants")
    ax1.set_ylabel("Stocks (kt)")
    ax1.set_title("LME Copper Warehouse Stocks & Warrant Cancellations")
    ax1.legend(loc="upper right")
    ax1.grid(True, alpha=0.3)

    # Middle: cancellation rate
    ax2.plot(df.index, df["cancelled_pct"] * 100, color="red", linewidth=1)
    ax2.axhline(30, color="darkred", linestyle="--", alpha=0.5, label="30% threshold")
    ax2.axhline(15, color="gray", linestyle=":", alpha=0.5, label="15% baseline")
    ax2.set_ylabel("Cancel Rate (%)")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    # Bottom: copper price
    ax3.plot(df.index, df["close_mt"], color="orange", linewidth=1)
    ax3.set_ylabel("Cu Price ($/t)")
    ax3.set_xlabel("Date")
    ax3.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    if save: _savefig(fig, "inventory_overview")
    return fig


def plot_regional_stocks(df, save=True):
    """Inventory by region: Asia vs Europe vs Americas."""
    fig, ax = plt.subplots(figsize=(FIG_WIDTH, FIG_HEIGHT * 0.6))
    ax.stackplot(df.index,
                 df["asia_stocks_kt"], df["europe_stocks_kt"], df["americas_stocks_kt"],
                 labels=["Asia", "Europe", "Americas"],
                 colors=["#FF6B6B", "#4ECDC4", "#45B7D1"], alpha=0.8)
    ax.set_ylabel("Stocks (kt)")
    ax.set_title("LME Copper Stocks by Region")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    if save: _savefig(fig, "regional_stocks")
    return fig


def plot_spread_analysis(df, save=True):
    """Cash-3M spread with backwardation/contango shading."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(FIG_WIDTH, FIG_HEIGHT),
                                    sharex=True, gridspec_kw={"height_ratios": [2, 1]})

    spread = df["cash_3m_spread"]
    ax1.plot(df.index, spread, color="navy", linewidth=1)
    ax1.fill_between(df.index, spread, 0,
                     where=spread > 0, alpha=0.3, color="red",
                     label="Backwardation (tight)")
    ax1.fill_between(df.index, spread, 0,
                     where=spread <= 0, alpha=0.3, color="blue",
                     label="Contango (surplus)")
    ax1.axhline(0, color="black", linewidth=0.5)
    ax1.set_ylabel("Cash-3M Spread ($/t)")
    ax1.set_title("LME Copper Cash-3M Spread")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Inventory for context
    ax2.plot(df.index, df["total_stocks_kt"], color="steelblue", linewidth=1)
    ax2.set_ylabel("Total Stocks (kt)")
    ax2.set_xlabel("Date")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    if save: _savefig(fig, "spread_analysis")
    return fig


def plot_signals(df, signals, save=True):
    """Trading signals decomposition."""
    fig, axes = plt.subplots(4, 1, figsize=(FIG_WIDTH, FIG_HEIGHT * 1.3),
                              sharex=True, gridspec_kw={"height_ratios": [1, 1, 1, 1]})

    axes[0].plot(df.index, signals.inventory_signal, color="steelblue", linewidth=0.8)
    axes[0].set_ylabel("Inventory Sig")
    axes[0].set_title("Spread Trading Signal Decomposition")
    axes[0].axhline(0, color="gray", linewidth=0.5)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(df.index, signals.warrant_signal, color="red", linewidth=0.8)
    axes[1].set_ylabel("Warrant Sig")
    axes[1].axhline(0, color="gray", linewidth=0.5)
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(df.index, signals.zscore_signal, color="purple", linewidth=0.8)
    axes[2].set_ylabel("Z-Score Sig")
    axes[2].axhline(0, color="gray", linewidth=0.5)
    axes[2].grid(True, alpha=0.3)

    axes[3].fill_between(df.index, signals.position, 0,
                         where=signals.position > 0, alpha=0.5, color="green", label="Long spread")
    axes[3].fill_between(df.index, signals.position, 0,
                         where=signals.position < 0, alpha=0.5, color="red", label="Short spread")
    axes[3].set_ylabel("Position")
    axes[3].set_xlabel("Date")
    axes[3].legend(fontsize=8)
    axes[3].grid(True, alpha=0.3)

    plt.tight_layout()
    if save: _savefig(fig, "trading_signals")
    return fig


def plot_backtest(result, save=True):
    """Backtest performance: cumulative P&L and drawdown."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(FIG_WIDTH, FIG_HEIGHT),
                                    sharex=True, gridspec_kw={"height_ratios": [3, 1]})

    # Cumulative P&L
    pnl = result.cumulative_pnl / 1e6
    ax1.plot(pnl.index, pnl.values, color="navy", linewidth=1.5)
    ax1.fill_between(pnl.index, pnl.values, 0,
                     where=pnl.values > 0, alpha=0.2, color="green")
    ax1.fill_between(pnl.index, pnl.values, 0,
                     where=pnl.values < 0, alpha=0.2, color="red")
    ax1.set_ylabel("Cumulative P&L ($M)")
    ax1.set_title(f"Spread Strategy Backtest | Sharpe: {result.sharpe:.2f} | "
                  f"Total: ${result.total_pnl / 1e6:,.1f}M | "
                  f"Win Rate: {result.win_rate:.1%}")
    ax1.grid(True, alpha=0.3)

    # Drawdown
    peak = result.cumulative_pnl.cummax()
    dd = (result.cumulative_pnl - peak) / 1e6
    ax2.fill_between(dd.index, dd.values, 0, alpha=0.5, color="red")
    ax2.set_ylabel("Drawdown ($M)")
    ax2.set_xlabel("Date")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    if save: _savefig(fig, "backtest_pnl")
    return fig


def plot_inventory_vs_spread(df, save=True):
    """Scatter: inventory level vs cash-3M spread (the key relationship)."""
    fig, ax = plt.subplots(figsize=(FIG_WIDTH * 0.7, FIG_HEIGHT * 0.6))

    scatter = ax.scatter(df["total_stocks_kt"], df["cash_3m_spread"],
                         c=df["cancelled_pct"], cmap="RdYlGn_r",
                         s=5, alpha=0.5)
    plt.colorbar(scatter, label="Cancelled Warrant %")

    # Regression line
    from scipy import stats
    mask = np.isfinite(df["total_stocks_kt"]) & np.isfinite(df["cash_3m_spread"])
    slope, intercept, r, p, _ = stats.linregress(
        df.loc[mask, "total_stocks_kt"], df.loc[mask, "cash_3m_spread"])
    x_range = np.array([df["total_stocks_kt"].min(), df["total_stocks_kt"].max()])
    ax.plot(x_range, intercept + slope * x_range, "r--", linewidth=2,
            label=f"R={r:.2f}, slope={slope:.1f}")

    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_xlabel("Total LME Stocks (kt)")
    ax.set_ylabel("Cash-3M Spread ($/t)")
    ax.set_title("Inventory Level vs Cash-3M Spread\n"
                 "(Low inventory = backwardation, High = contango)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    if save: _savefig(fig, "inventory_vs_spread")
    return fig


def generate_all_charts(df, signals, result):
    print("\n-- Generating LME Charts --\n")
    plot_inventory_overview(df)
    plot_regional_stocks(df)
    plot_spread_analysis(df)
    plot_inventory_vs_spread(df)
    plot_signals(df, signals)
    plot_backtest(result)
    print(f"  All charts saved to {REPORT_DIR}/")
