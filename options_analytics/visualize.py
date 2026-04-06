"""Options Analytics Visualizations."""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib import cm
from config import REPORT_DIR, FIG_WIDTH, FIG_HEIGHT, DPI


def _savefig(fig, name):
    path = os.path.join(REPORT_DIR, f"oa_{name}.png")
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [plot] Saved {path}")


def plot_vol_cone(vol_cone, save=True):
    """Volatility cone: percentile bands across windows."""
    fig, ax = plt.subplots(figsize=(FIG_WIDTH * 0.8, FIG_HEIGHT * 0.6))
    windows = vol_cone.index.values
    p_cols = [c for c in vol_cone.columns if c.startswith("p")]
    percentiles = sorted([int(c[1:]) for c in p_cols])

    for i in range(len(percentiles) // 2):
        lo, hi = f"p{percentiles[i]}", f"p{percentiles[-(i + 1)]}"
        ax.fill_between(windows, vol_cone[lo] * 100, vol_cone[hi] * 100,
                        alpha=0.2 + 0.1 * i, color="steelblue",
                        label=f"{percentiles[i]}th-{percentiles[-(i + 1)]}th")

    ax.plot(windows, vol_cone["p50"] * 100, "b--", linewidth=1, label="Median")
    ax.plot(windows, vol_cone["current"] * 100, "ro-", markersize=8,
            linewidth=2, label="Current", zorder=5)

    ax.set_xlabel("Window (trading days)")
    ax.set_ylabel("Annualized Volatility (%)")
    ax.set_title("Copper Volatility Cone")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.3)
    if save: _savefig(fig, "vol_cone")
    return fig


def plot_vol_surface_3d(vol_surface, save=True):
    """3D implied volatility surface."""
    fig = plt.figure(figsize=(FIG_WIDTH, FIG_HEIGHT))
    ax = fig.add_subplot(111, projection="3d")

    pivot = vol_surface.pivot_table(
        values="implied_vol", index="moneyness", columns="expiry_months",
    )
    X, Y = np.meshgrid(pivot.columns.values, pivot.index.values)
    Z = pivot.values * 100

    surf = ax.plot_surface(X, Y, Z, cmap=cm.viridis, alpha=0.8, edgecolor="gray", linewidth=0.3)
    ax.set_xlabel("Expiry (months)")
    ax.set_ylabel("Moneyness (K/F)")
    ax.set_zlabel("Implied Vol (%)")
    ax.set_title("Copper Implied Volatility Surface")
    fig.colorbar(surf, shrink=0.5, label="IV (%)")

    if save: _savefig(fig, "vol_surface_3d")
    return fig


def plot_vol_smile(vol_surface, save=True):
    """Vol smile per expiry."""
    fig, ax = plt.subplots(figsize=(FIG_WIDTH * 0.8, FIG_HEIGHT * 0.6))
    for T in sorted(vol_surface["expiry_months"].unique()):
        subset = vol_surface[vol_surface["expiry_months"] == T]
        ax.plot(subset["moneyness"], subset["implied_vol"] * 100, "-o",
                markersize=4, label=f"{T}M")
    ax.axvline(1.0, color="gray", linestyle=":", alpha=0.5)
    ax.set_xlabel("Moneyness (K/F)")
    ax.set_ylabel("Implied Vol (%)")
    ax.set_title("Copper Vol Smile by Expiry")
    ax.legend(title="Expiry"); ax.grid(True, alpha=0.3)
    if save: _savefig(fig, "vol_smile")
    return fig


def plot_term_structure(vol_surface, save=True):
    """ATM vol term structure."""
    fig, ax = plt.subplots(figsize=(FIG_WIDTH * 0.7, FIG_HEIGHT * 0.5))
    atm = vol_surface[vol_surface["moneyness"] == 1.0]
    ax.plot(atm["expiry_months"], atm["implied_vol"] * 100, "b-o", linewidth=2, markersize=8)
    ax.set_xlabel("Expiry (months)")
    ax.set_ylabel("ATM Implied Vol (%)")
    ax.set_title("Vol Term Structure (ATM)")
    ax.grid(True, alpha=0.3)
    if save: _savefig(fig, "vol_term_structure")
    return fig


def plot_greeks_dashboard(greeks_df, strike, T, save=True):
    """Greeks dashboard: delta, gamma, vega, theta vs spot."""
    fig, axes = plt.subplots(2, 2, figsize=(FIG_WIDTH, FIG_HEIGHT))

    for ax, col, title, color in [
        (axes[0, 0], "delta_call", "Delta (Call)", "blue"),
        (axes[0, 1], "gamma", "Gamma", "green"),
        (axes[1, 0], "vega", "Vega (per 1% vol)", "purple"),
        (axes[1, 1], "theta_call", "Theta (Call, per day)", "red"),
    ]:
        ax.plot(greeks_df["spot"], greeks_df[col], color=color, linewidth=2)
        ax.axvline(strike, color="gray", linestyle=":", alpha=0.5, label=f"Strike: ${strike:,.0f}")
        ax.set_xlabel("Spot ($/t)")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
        ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))

    plt.suptitle(f"Greeks Dashboard (K=${strike:,.0f}, T={T:.1f}yr)", fontweight="bold")
    plt.tight_layout()
    if save: _savefig(fig, "greeks_dashboard")
    return fig


def plot_skew_analysis(skew_df, save=True):
    """Risk reversal and butterfly by expiry."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FIG_WIDTH, FIG_HEIGHT * 0.5))

    ax1.bar(skew_df["expiry_months"], skew_df["risk_reversal"] * 100,
            color=["red" if x < 0 else "green" for x in skew_df["risk_reversal"]])
    ax1.axhline(0, color="black", linewidth=0.5)
    ax1.set_xlabel("Expiry (months)"); ax1.set_ylabel("Risk Reversal (%)")
    ax1.set_title("25-Delta Risk Reversal\n(negative = put skew)")
    ax1.grid(True, alpha=0.3)

    ax2.bar(skew_df["expiry_months"], skew_df["butterfly"] * 100, color="steelblue")
    ax2.set_xlabel("Expiry (months)"); ax2.set_ylabel("Butterfly (%)")
    ax2.set_title("25-Delta Butterfly\n(curvature of smile)")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    if save: _savefig(fig, "skew_analysis")
    return fig


def plot_historical_vol(rvol_df, save=True):
    """Historical realized vol time series."""
    fig, ax = plt.subplots(figsize=(FIG_WIDTH, FIG_HEIGHT * 0.6))
    cols = [c for c in rvol_df.columns if c.startswith("rvol")]
    for col in cols:
        window = col.split("_")[1]
        ax.plot(rvol_df.index, rvol_df[col] * 100, label=window, linewidth=1)
    ax.set_xlabel("Date"); ax.set_ylabel("Annualized Vol (%)")
    ax.set_title("Copper Realized Volatility")
    ax.legend(); ax.grid(True, alpha=0.3)
    if save: _savefig(fig, "historical_vol")
    return fig


def generate_all_charts(vol_cone, vol_surface, rvol_df, greeks_df,
                        skew_df, strike, T):
    print("\n-- Generating Options Analytics Charts --\n")
    plot_vol_cone(vol_cone)
    plot_vol_surface_3d(vol_surface)
    plot_vol_smile(vol_surface)
    plot_term_structure(vol_surface)
    plot_greeks_dashboard(greeks_df, strike, T)
    plot_skew_analysis(skew_df)
    plot_historical_vol(rvol_df)
    print(f"  All charts saved to {REPORT_DIR}/")
