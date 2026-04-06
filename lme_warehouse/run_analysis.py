"""
LME Warehouse Inventory Analysis & Spread Trading

Usage:
    cd energy/lme_warehouse
    python run_analysis.py
"""
import sys, os, time
from datetime import datetime
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import REPORT_DIR


def main():
    t0 = time.time()
    print("=" * 60)
    print("  LME WAREHOUSE INVENTORY & SPREAD TRADING")
    print(f"  Run: {datetime.now():%Y-%m-%d %H:%M}")
    print("=" * 60)

    # Step 1: Build data
    print("\n-- Step 1: Build LME Warehouse Dataset --\n")
    from data_builder import load_data
    df = load_data()

    # Step 2: Inventory analysis
    print("\n-- Step 2: Inventory Analysis --\n")
    recent = df.tail(252)
    print(f"  Current stocks: {df['total_stocks_kt'].iloc[-1]:.0f} kt")
    print(f"  1Y range: {recent['total_stocks_kt'].min():.0f} - "
          f"{recent['total_stocks_kt'].max():.0f} kt")
    print(f"  Current cancelled: {df['cancelled_pct'].iloc[-1]:.1%}")
    print(f"  Days of consumption: {df['stock_days_of_consumption'].iloc[-1]:.1f}")

    # Regional breakdown
    print(f"\n  Regional breakdown (current):")
    print(f"    Asia:     {df['asia_stocks_kt'].iloc[-1]:.0f} kt "
          f"({df['asia_stocks_kt'].iloc[-1] / df['total_stocks_kt'].iloc[-1]:.0%})")
    print(f"    Europe:   {df['europe_stocks_kt'].iloc[-1]:.0f} kt")
    print(f"    Americas: {df['americas_stocks_kt'].iloc[-1]:.0f} kt")

    # Step 3: Spread analysis
    print("\n-- Step 3: Cash-3M Spread Analysis --\n")
    spread = df["cash_3m_spread"]
    print(f"  Current spread: ${spread.iloc[-1]:.0f}/t "
          f"({'BACKWARDATION' if spread.iloc[-1] > 0 else 'CONTANGO'})")
    print(f"  1Y mean: ${recent['cash_3m_spread'].mean():.0f}/t")
    print(f"  1Y range: ${recent['cash_3m_spread'].min():.0f} to "
          f"${recent['cash_3m_spread'].max():.0f}")

    # Correlation
    from scipy import stats
    corr, p = stats.pearsonr(
        df["total_stocks_kt"].dropna(),
        df["cash_3m_spread"].reindex(df["total_stocks_kt"].dropna().index).dropna(),
    )
    print(f"  Inventory-Spread correlation: {corr:.3f} (p={p:.2e})")
    print(f"    -> {'Strong' if abs(corr) > 0.5 else 'Moderate'}: "
          f"low inventory = backwardation")

    # Step 4: Generate trading signals
    print("\n-- Step 4: Generate Spread Trading Signals --\n")
    from spread_trading import generate_signals
    signals = generate_signals(df)

    pos = signals.position
    print(f"  Current signal: {signals.combined_signal.iloc[-1]:.2f}")
    print(f"  Current position: {'LONG' if pos.iloc[-1] > 0 else 'SHORT' if pos.iloc[-1] < 0 else 'FLAT'}")
    print(f"  Time in market: {(pos != 0).mean():.1%}")
    print(f"  Long / Short / Flat: "
          f"{(pos > 0).mean():.0%} / {(pos < 0).mean():.0%} / {(pos == 0).mean():.0%}")

    # Step 5: Backtest
    print("\n-- Step 5: Backtest Spread Strategy --\n")
    from spread_trading import backtest_spread
    result = backtest_spread(df, signals)

    print(f"  Total P&L:      ${result.total_pnl / 1e6:,.1f}M")
    print(f"  Sharpe Ratio:   {result.sharpe:.2f}")
    print(f"  Max Drawdown:   ${result.max_drawdown / 1e6:,.1f}M")
    print(f"  Win Rate:       {result.win_rate:.1%}")
    print(f"  Avg Daily P&L:  ${result.avg_trade_pnl:,.0f}")
    print(f"  Trades:         {result.n_trades}")
    print(f"\n  Breakdown:")
    print(f"    Gross P&L:    ${result.details['gross_pnl'] / 1e6:,.1f}M")
    print(f"    Txn Costs:    ${result.details['total_txn_cost'] / 1e6:,.1f}M")
    print(f"    Carry Costs:  ${result.details['total_carry_cost'] / 1e6:,.1f}M")

    # Step 6: Charts
    print("\n-- Step 6: Generate Charts --\n")
    from visualize import generate_all_charts
    generate_all_charts(df, signals, result)

    # Step 7: Export
    print("\n-- Step 7: Export --\n")
    df.to_csv(os.path.join(REPORT_DIR, "lme_warehouse_data.csv"))
    result.daily_pnl.to_csv(os.path.join(REPORT_DIR, "lme_spread_pnl.csv"))
    print(f"  Exported to {REPORT_DIR}/")

    elapsed = time.time() - t0
    print(f"\n{'=' * 60}")
    print(f"  Pipeline complete in {elapsed:.1f}s")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
