"""
Hedge Book Simulator — Main Pipeline

Simulates a copper mining company's hedge program:
1. Fetch copper price history & build forward curve
2. Build 4 hedge strategies (futures, put, collar, rolling)
3. Run daily mark-to-market
4. Test hedge effectiveness (IFRS 9)
5. Scenario analysis (6 scenarios × 4 strategies)
6. Monte Carlo VaR
7. Generate all visualizations

Usage:
    cd energy/hedge_book
    python run_hedge.py
"""
import sys
import os
import time
from datetime import datetime

# Ensure hedge_book directory is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    REPORT_DIR, LBS_PER_MT, CASH_COST_PER_MT,
    MONTHLY_PRODUCTION_MT, ANNUAL_PRODUCTION_MT,
)


class TeeWriter:
    """Dual output: console + log file."""
    def __init__(self, log_path: str):
        self.terminal = sys.__stdout__
        self.log_file = open(log_path, "w", encoding="utf-8")

    def write(self, msg):
        try:
            self.terminal.write(msg)
        except UnicodeEncodeError:
            self.terminal.write(msg.encode("ascii", "replace").decode("ascii"))
        self.log_file.write(msg)

    def flush(self):
        self.terminal.flush()
        self.log_file.flush()

    def close(self):
        self.log_file.close()


def _log_section(title: str, step: int):
    print(f"\n{'=' * 60}")
    print(f"  Step {step}: {title}")
    print(f"{'=' * 60}\n")


def main():
    t0 = time.time()
    log_path = os.path.join(REPORT_DIR, f"hedge_run_{datetime.now():%Y%m%d_%H%M%S}.log")
    tee = TeeWriter(log_path)
    sys.stdout = tee

    print("=" * 60)
    print("  COPPER PRODUCER HEDGE BOOK SIMULATOR")
    print(f"  Producer: {ANNUAL_PRODUCTION_MT / 1000:.0f} kt/year copper mine")
    print(f"  AISC: ${CASH_COST_PER_MT:,.0f}/tonne")
    print(f"  Run: {datetime.now():%Y-%m-%d %H:%M}")
    print("=" * 60)

    # ── Step 1: Fetch data & build forward curve ─────────────────
    _log_section("Fetch Copper Price History & Build Forward Curve", 1)

    from forward_curve import fetch_copper_price_history, build_forward_curve, curve_to_dataframe

    price_df = fetch_copper_price_history()
    print(f"  Price history: {price_df.index[0]:%Y-%m-%d} to {price_df.index[-1]:%Y-%m-%d}")
    print(f"  Latest close: ${price_df['Close'].iloc[-1]:.4f}/lb "
          f"= ${price_df['Close'].iloc[-1] * LBS_PER_MT:,.0f}/tonne")

    # Convert spot to $/tonne
    spot_per_tonne = price_df["Close"].iloc[-1] * LBS_PER_MT
    curve = build_forward_curve(spot=spot_per_tonne)

    print(f"\n  Forward curve ({curve.contango_backwardation}):")
    print(f"  Spot:    ${curve.spot:,.0f}/t")
    print(f"  3M fwd:  ${curve.forward_prices[2]:,.0f}/t")
    print(f"  12M fwd: ${curve.forward_prices[11]:,.0f}/t")
    print(f"  Carry:   {curve.carry * 100:.2f}% annualized")
    print(f"  Implied convenience yield: {curve.implied_convenience_yield * 100:.2f}%")

    # ── Step 2: Build hedge strategies ───────────────────────────
    _log_section("Build Hedge Strategies", 2)

    from hedge_strategies import build_all_strategies

    hedge_books = build_all_strategies(curve)

    for name, book in hedge_books.items():
        print(f"\n  [{name.upper()}]")
        print(f"  Positions: {book.n_positions}")
        print(f"  Total hedged: {book.total_hedged_mt:,.0f} tonnes")
        print(f"  Hedge ratio: {book.hedge_ratio:.1%}")
        print(f"  Total premium: ${book.total_premium:,.0f}")

    # ── Step 3: Daily Mark-to-Market ─────────────────────────────
    _log_section("Daily Mark-to-Market", 3)

    from mtm import compute_daily_mtm, compare_strategies

    mtm_results = {}
    for name, book in hedge_books.items():
        mtm = compute_daily_mtm(book, price_df)
        mtm_results[name] = mtm
        eff = mtm.effective_price.dropna()
        margin = mtm.operating_margin.dropna()
        print(f"  [{name}] Avg effective price: ${eff.mean():,.0f}/t  "
              f"| Margin range: ${margin.min():,.0f} to ${margin.max():,.0f}/t")

    comparison = compare_strategies(mtm_results)
    print(f"\n  Strategy Comparison:")
    print(comparison.to_string())

    # ── Step 4: Hedge Effectiveness (IFRS 9) ─────────────────────
    _log_section("Hedge Effectiveness Testing (IFRS 9)", 4)

    from hedge_effectiveness import run_effectiveness_tests, format_effectiveness_report

    # Use price in $/tonne for effectiveness tests
    price_mt = price_df["Close"] * LBS_PER_MT

    effectiveness = {}
    for name, mtm in mtm_results.items():
        results = run_effectiveness_tests(mtm, price_mt)
        effectiveness[name] = results
        report = format_effectiveness_report(results, name)
        print(report)

    # ── Step 5: Scenario Analysis ────────────────────────────────
    _log_section("Scenario Analysis (6 Scenarios x 4 Strategies)", 5)

    from scenario_analysis import run_all_scenarios

    scenario_df = run_all_scenarios(hedge_books, spot_per_tonne)
    print("\n  Effective Price by Scenario ($/tonne):")
    eff_cols = [c for c in scenario_df.columns if c.endswith("_eff_price")]
    print(scenario_df[eff_cols].to_string(float_format="${:,.0f}".format))

    print("\n  Protection Value by Scenario ($):")
    prot_cols = [c for c in scenario_df.columns if c.endswith("_protection")]
    print(scenario_df[prot_cols].to_string(float_format="${:,.0f}".format))

    # ── Step 6: Monte Carlo VaR ──────────────────────────────────
    _log_section("Monte Carlo VaR / CVaR", 6)

    from scenario_analysis import monte_carlo_var

    var_results = {}
    for name, book in hedge_books.items():
        var = monte_carlo_var(book, spot_per_tonne)
        var_results[name] = var
        print(f"  [{name}]")
        print(f"    Hedged margin:   ${var['hedged_margin_mean'] / 1e6:,.1f}M "
              f"+/- ${var['hedged_margin_std'] / 1e6:,.1f}M")
        print(f"    VaR (95%):       ${var['hedged_var'] / 1e6:,.1f}M")
        print(f"    CVaR:            ${var['hedged_cvar'] / 1e6:,.1f}M")
        print(f"    Unhedged VaR:    ${var['unhedged_var'] / 1e6:,.1f}M")
        print(f"    VaR reduction:   {var['var_reduction_pct']:.1f}%")
        print()

    # ── Step 7: Generate Charts ──────────────────────────────────
    _log_section("Generate Visualizations", 7)

    from visualize import generate_all_charts

    # Use the futures strategy VaR for the MC chart
    generate_all_charts(
        curve=curve,
        hedge_books=hedge_books,
        mtm_results=mtm_results,
        scenario_df=scenario_df,
        var_results=var_results.get("futures", list(var_results.values())[0]),
    )

    # ── Step 8: Export Summary ───────────────────────────────────
    _log_section("Export Summary", 8)

    # Save scenario results
    scenario_path = os.path.join(REPORT_DIR, "scenario_results.csv")
    scenario_df.to_csv(scenario_path)
    print(f"  Saved scenario results to {scenario_path}")

    # Save strategy comparison
    comp_path = os.path.join(REPORT_DIR, "strategy_comparison.csv")
    comparison.to_csv(comp_path)
    print(f"  Saved strategy comparison to {comp_path}")

    # Save hedge book summaries
    for name, book in hedge_books.items():
        summary_path = os.path.join(REPORT_DIR, f"hedge_book_{name}.csv")
        book.summary().to_csv(summary_path, index=False)
        print(f"  Saved {name} hedge book to {summary_path}")

    elapsed = time.time() - t0
    print(f"\n{'=' * 60}")
    print(f"  Pipeline complete in {elapsed:.1f}s")
    print(f"  All outputs in: {REPORT_DIR}/")
    print(f"{'=' * 60}")

    sys.stdout = sys.__stdout__
    tee.close()


if __name__ == "__main__":
    main()
