"""
Project 3: Event Study — Sanctions & Export Controls
=====================================================
Test whether US sanctions on Iran/Venezuela/Russia cause statistically
significant abnormal returns in crude oil and downstream petrochemicals.

Method:
  1. Estimate market model in [-120, -10] window before event
  2. Compute abnormal returns (AR) = actual - predicted
  3. Cumulate over event window [-1, +10] -> CAR
  4. Cross-event t-test on CARs
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

from config import (
    REPORT_DIR, SANCTIONS_EVENTS, CHINA_EXPORT_CONTROLS,
    EVENT_WINDOW, ESTIMATION_WINDOW,
)
from data_loader import load_all


def event_study(returns: pd.Series, market_returns: pd.Series,
                event_dates: list, est_window=ESTIMATION_WINDOW,
                ev_window=EVENT_WINDOW) -> dict:
    """
    Run event study for a single asset.
    Returns CARs, average CAR, t-stat, p-value, and daily average ARs.
    """
    cars = []
    daily_ars = []
    valid_events = []

    for date_str in event_dates:
        date = pd.Timestamp(date_str)
        # Find nearest trading day
        if date not in returns.index:
            mask = returns.index >= date
            if mask.any():
                date = returns.index[mask][0]
            else:
                continue

        idx = returns.index.get_loc(date)

        # Check bounds
        est_start = idx + est_window[0]
        est_end = idx + est_window[1]
        ev_start = idx + ev_window[0]
        ev_end = idx + ev_window[1]

        if est_start < 0 or ev_end >= len(returns):
            continue

        # Estimation window
        y_est = returns.iloc[est_start:est_end].values
        x_est = market_returns.iloc[est_start:est_end].values

        # Remove NaN
        mask = ~(np.isnan(y_est) | np.isnan(x_est))
        if mask.sum() < 30:
            continue
        y_est, x_est = y_est[mask], x_est[mask]

        # Market model: y = alpha + beta * x
        beta = np.cov(y_est, x_est)[0, 1] / np.var(x_est) if np.var(x_est) > 0 else 0
        alpha = np.mean(y_est) - beta * np.mean(x_est)

        # Event window
        actual = returns.iloc[ev_start:ev_end + 1].values
        mkt = market_returns.iloc[ev_start:ev_end + 1].values
        expected = alpha + beta * mkt
        ar = actual - expected

        # Handle NaN
        if np.any(np.isnan(ar)):
            ar = np.nan_to_num(ar, nan=0.0)

        car = np.nansum(ar)
        cars.append(car)
        daily_ars.append(ar)
        valid_events.append(date_str)

    if len(cars) < 3:
        return {"n_events": len(cars), "avg_car": np.nan, "t_stat": np.nan,
                "p_val": np.nan, "cars": cars, "valid_events": valid_events}

    cars = np.array(cars)
    avg_car = np.mean(cars)
    se = np.std(cars, ddof=1) / np.sqrt(len(cars))
    t_stat = avg_car / se if se > 0 else 0
    p_val = 2 * (1 - stats.t.cdf(abs(t_stat), df=len(cars) - 1))

    # Average daily AR path
    max_len = ev_window[1] - ev_window[0] + 1
    padded = np.array([np.pad(ar, (0, max_len - len(ar)), constant_values=np.nan)
                       for ar in daily_ars])
    avg_daily_ar = np.nanmean(padded, axis=0)

    return {
        "n_events": len(cars),
        "avg_car": avg_car,
        "t_stat": t_stat,
        "p_val": p_val,
        "cars": cars,
        "valid_events": valid_events,
        "avg_daily_ar": avg_daily_ar,
    }


def run():
    print("=" * 70)
    print("PROJECT 3: EVENT STUDY — SANCTIONS & EXPORT CONTROLS")
    print("=" * 70)

    # 1. Load data
    print("\n[1] Loading data ...")
    raw = load_all()
    log_ret = np.log(raw / raw.shift(1))

    # Use SPY as market benchmark
    if "spy" not in log_ret.columns:
        print("  WARN: SPY not found, using equal-weight commodity index as market")
        commod_cols = [c for c in log_ret.columns if c in
                       ["gold", "silver", "copper", "wti", "brent", "natgas"]]
        market = log_ret[commod_cols].mean(axis=1)
    else:
        market = log_ret["spy"]

    # -- Test A: Oil Sanctions -> Crude Oil ---------------------------
    print("\n[2] Event Study A: Oil Sanctions -> Crude & Downstream")
    print("-" * 50)

    sanction_dates = list(SANCTIONS_EVENTS.keys())
    targets_sanctions = {
        "WTI":        "wti",
        "Brent":      "brent",
        "NatGas":     "natgas",
        "Gasoline":   "rbob",
        "HeatingOil": "heating_oil",
        "Gold":       "gold",
        "Copper":     "copper",
    }

    results_a = {}
    for name, col in targets_sanctions.items():
        if col not in log_ret.columns:
            continue
        r = event_study(log_ret[col], market, sanction_dates)
        results_a[name] = r
        sig = "***" if r["p_val"] < 0.01 else "**" if r["p_val"] < 0.05 else "*" if r["p_val"] < 0.10 else ""
        print(f"  {name:12s}: CAR={r['avg_car']:+.2%}  t={r['t_stat']:+.2f}  "
              f"p={r['p_val']:.3f}  n={r['n_events']}  {sig}")

    # -- Test B: China Export Controls -> Metals ----------------------
    print("\n[3] Event Study B: China Export Controls -> Metals")
    print("-" * 50)

    china_dates = list(CHINA_EXPORT_CONTROLS.keys())
    targets_china = {
        "Gold":      "gold",
        "Silver":    "silver",
        "Copper":    "copper",
        "Platinum":  "platinum",
    }

    results_b = {}
    for name, col in targets_china.items():
        if col not in log_ret.columns:
            continue
        r = event_study(log_ret[col], market, china_dates)
        results_b[name] = r
        sig = "***" if r["p_val"] < 0.01 else "**" if r["p_val"] < 0.05 else "*" if r["p_val"] < 0.10 else ""
        print(f"  {name:12s}: CAR={r['avg_car']:+.2%}  t={r['t_stat']:+.2f}  "
              f"p={r['p_val']:.3f}  n={r['n_events']}  {sig}")

    # -- Test C: Sanctions by sub-group ------------------------------
    print("\n[4] Sanctions by target country -> WTI")
    print("-" * 50)

    iran_dates = [d for d, desc in SANCTIONS_EVENTS.items() if "Iran" in desc or "JCPOA" in desc]
    venez_dates = [d for d, desc in SANCTIONS_EVENTS.items() if "Venezuel" in desc or "PDVSA" in desc]
    russia_dates = [d for d, desc in SANCTIONS_EVENTS.items() if "Russia" in desc or "price cap" in desc]
    hormuz_dates = [d for d, desc in SANCTIONS_EVENTS.items()
                    if "Hormuz" in desc or "Epic Fury" in desc or "IRGC" in desc
                    or "naval mines" in desc or "reopen" in desc]

    for label, dates in [("Iran(all)", iran_dates),
                         ("Iran-Hormuz26", hormuz_dates),
                         ("Venezuela", venez_dates),
                         ("Russia", russia_dates)]:
        if "wti" in log_ret.columns and len(dates) >= 2:
            r = event_study(log_ret["wti"], market, dates)
            print(f"  {label:12s}: CAR={r['avg_car']:+.2%}  t={r['t_stat']:+.2f}  "
                  f"p={r['p_val']:.3f}  n={r['n_events']}")

    # -- Test D: 2026 Hormuz Crisis Deep-Dive ----------------------------
    print("\n[5] 2026 Iran-Hormuz Crisis: Multi-Asset Impact")
    print("-" * 50)

    # Use only the key escalation events
    hormuz_key = [
        "2026-02-28",  # US-Israel strikes
        "2026-03-04",  # IRGC claims Hormuz
        "2026-03-10",  # Naval mines
        "2026-03-27",  # Formal closure
    ]

    hormuz_targets = {
        "WTI":         "wti",
        "Brent":       "brent",
        "NatGas":      "natgas",
        "Gasoline":    "rbob",
        "HeatingOil":  "heating_oil",
        "Gold":        "gold",
        "Silver":      "silver",
        "Copper":      "copper",
        "Platinum":    "platinum",
        "DXY":         "dxy",
        "SPY":         "spy",
        "EEM":         "eem",
        "FXI":         "fxi",
        "XLE":         "xle",
        "GDX":         "gdx",
    }

    results_hormuz = {}
    for name, col in hormuz_targets.items():
        if col not in log_ret.columns:
            continue
        r = event_study(log_ret[col], market, hormuz_key,
                        ev_window=(-1, 5))  # shorter window, events are close
        results_hormuz[name] = r
        sig = "***" if r["p_val"] < 0.01 else "**" if r["p_val"] < 0.05 else "*" if r["p_val"] < 0.10 else ""
        print(f"  {name:12s}: CAR={r['avg_car']:+.2%}  t={r['t_stat']:+.2f}  "
              f"p={r['p_val']:.3f}  n={r['n_events']}  {sig}")

    # -- Test E: WTI price path around Feb 28 strike ---------------------
    print("\n[6] WTI Price Path: Feb-Mar 2026 Crisis")
    print("-" * 50)

    if "wti" in raw.columns:
        wti_crisis = raw["wti"].loc["2026-01-15":"2026-04-03"]
        if len(wti_crisis) > 0:
            pre_price = wti_crisis.iloc[0]
            peak_price = wti_crisis.max()
            peak_date = wti_crisis.idxmax()
            current = wti_crisis.iloc[-1]
            print(f"  Pre-crisis (Jan 15): ${pre_price:.2f}")
            print(f"  Peak:                ${peak_price:.2f} ({peak_date.date()})")
            print(f"  Current:             ${current:.2f}")
            print(f"  Peak rally:          {(peak_price/pre_price - 1)*100:+.1f}%")
            print(f"  From pre to now:     {(current/pre_price - 1)*100:+.1f}%")

            # Weekly returns during crisis
            print("\n  Weekly returns during crisis:")
            weekly = wti_crisis.resample("W-FRI").last().pct_change() * 100
            for date, ret in weekly.dropna().items():
                print(f"    {date.date()}: {ret:+.1f}%")

    # -- Plots -------------------------------------------------------
    print("\n[7] Plotting ...")
    fig, axes = plt.subplots(2, 3, figsize=(22, 12))

    # A1: CAR bar chart for sanctions
    ax = axes[0, 0]
    names = list(results_a.keys())
    cars = [results_a[n]["avg_car"] * 100 for n in names]
    pvals = [results_a[n]["p_val"] for n in names]
    colors = ["darkgreen" if p < 0.05 else "lightgreen" if p < 0.10 else "lightgray" for p in pvals]
    ax.bar(names, cars, color=colors)
    ax.set_ylabel("Average CAR (%)")
    ax.set_title("Sanctions -> Commodity CARs\n(dark=p<0.05, light=p<0.10)")
    ax.grid(True, alpha=0.3, axis="y")
    ax.axhline(0, color="black", linewidth=0.5)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

    # A2: Average daily AR path for WTI around sanctions
    ax = axes[0, 1]
    if "WTI" in results_a and "avg_daily_ar" in results_a["WTI"]:
        ar_path = results_a["WTI"]["avg_daily_ar"]
        days = range(EVENT_WINDOW[0], EVENT_WINDOW[0] + len(ar_path))
        cum_ar = np.cumsum(ar_path) * 100
        ax.bar(days, ar_path * 100, color="steelblue", alpha=0.6, label="Daily AR")
        ax.plot(days, cum_ar, color="red", linewidth=2, label="Cumulative AR")
        ax.axvline(0, color="black", linestyle="--", linewidth=0.5)
        ax.set_xlabel("Days relative to event")
        ax.set_ylabel("Abnormal Return (%)")
        ax.set_title("WTI: Average Daily AR Path (Sanctions)")
        ax.legend()
    ax.grid(True, alpha=0.3)

    # B1: CAR bar chart for China export controls
    ax = axes[1, 0]
    if results_b:
        names = list(results_b.keys())
        cars = [results_b[n]["avg_car"] * 100 for n in names]
        pvals = [results_b[n]["p_val"] for n in names]
        colors = ["darkgreen" if p < 0.05 else "lightgreen" if p < 0.10 else "lightgray" for p in pvals]
        ax.bar(names, cars, color=colors)
        ax.set_ylabel("Average CAR (%)")
        ax.set_title("China Export Controls -> Metal CARs")
        ax.grid(True, alpha=0.3, axis="y")
        ax.axhline(0, color="black", linewidth=0.5)

    # B2: Individual event CARs for WTI (scatter)
    ax = axes[1, 1]
    if "WTI" in results_a:
        cars_wti = results_a["WTI"]["cars"]
        events = results_a["WTI"]["valid_events"]
        ax.barh(range(len(cars_wti)), np.array(cars_wti) * 100,
                color=["green" if c > 0 else "red" for c in cars_wti])
        ax.set_yticks(range(len(events)))
        labels = [f"{d}: {SANCTIONS_EVENTS.get(d, '')[:30]}" for d in events]
        ax.set_yticklabels(labels, fontsize=7)
        ax.set_xlabel("CAR (%)")
        ax.set_title("Individual Sanction Events -> WTI CAR")
        ax.axvline(0, color="black", linewidth=0.5)
    ax.grid(True, alpha=0.3, axis="x")

    # C1: 2026 Hormuz Crisis multi-asset CARs
    ax = axes[0, 2]
    if results_hormuz:
        names_h = list(results_hormuz.keys())
        cars_h = [results_hormuz[n]["avg_car"] * 100 for n in names_h]
        colors_h = ["darkred" if c > 5 else "red" if c > 0 else "blue" for c in cars_h]
        ax.barh(range(len(names_h)), cars_h, color=colors_h)
        ax.set_yticks(range(len(names_h)))
        ax.set_yticklabels(names_h, fontsize=8)
        ax.set_xlabel("Average CAR (%)")
        ax.set_title("2026 Iran-Hormuz Crisis\nMulti-Asset CARs ([-1,+5] window)")
        ax.axvline(0, color="black", linewidth=0.5)
    ax.grid(True, alpha=0.3, axis="x")

    # C2: WTI price path during Feb-Mar 2026
    ax = axes[1, 2]
    if "wti" in raw.columns:
        wti_path = raw["wti"].loc["2026-01-15":"2026-04-03"]
        if len(wti_path) > 0:
            ax.plot(wti_path.index, wti_path.values, linewidth=2, color="black")
            # Mark key events
            event_markers = {
                "2026-02-28": "US strikes Iran",
                "2026-03-04": "IRGC claims Hormuz",
                "2026-03-10": "Naval mines",
                "2026-03-19": "US reopening op",
                "2026-03-27": "Formal closure",
            }
            for date_str, label in event_markers.items():
                dt = pd.Timestamp(date_str)
                if dt in wti_path.index or (wti_path.index >= dt).any():
                    nearest = wti_path.index[wti_path.index >= dt]
                    if len(nearest) > 0:
                        dt_near = nearest[0]
                        price = wti_path.loc[dt_near]
                        ax.axvline(dt_near, color="red", alpha=0.4, linestyle="--")
                        ax.annotate(label, xy=(dt_near, price),
                                    xytext=(10, 10), textcoords="offset points",
                                    fontsize=6, color="red",
                                    arrowprops=dict(arrowstyle="->", color="red", lw=0.5))
            ax.set_title("WTI Price Path: 2026 Iran-Hormuz Crisis")
            ax.set_ylabel("$/barrel")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig_path = os.path.join(REPORT_DIR, "03_event_study.png")
    fig.savefig(fig_path, dpi=150)
    plt.close()
    print(f"  Saved: {fig_path}")

    print("\n[DONE] Project 3 complete.")
    return results_a, results_b, results_hormuz


if __name__ == "__main__":
    run()
