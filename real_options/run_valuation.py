"""
Mine Real Options Valuation — Main Pipeline

Usage:
    cd energy/real_options
    python run_valuation.py
"""
import sys, os, time
from datetime import datetime
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    REPORT_DIR, SPOT_PRICE, PRICE_VOL, AISC, MINE_LIFE_YEARS,
    ANNUAL_PRODUCTION_KT, N_PATHS, SHUTDOWN_COST, RESTART_COST,
    ABANDON_COST, DISCOUNT_RATE,
)


class TeeWriter:
    def __init__(self, log_path):
        self.terminal = sys.__stdout__
        self.log_file = open(log_path, "w", encoding="utf-8")
    def write(self, msg):
        try: self.terminal.write(msg)
        except UnicodeEncodeError: self.terminal.write(msg.encode("ascii", "replace").decode())
        self.log_file.write(msg)
    def flush(self):
        self.terminal.flush(); self.log_file.flush()
    def close(self):
        self.log_file.close()


def _log_section(title, step):
    print(f"\n{'=' * 60}\n  Step {step}: {title}\n{'=' * 60}\n")


def main():
    t0 = time.time()
    log_path = os.path.join(REPORT_DIR, f"ro_run_{datetime.now():%Y%m%d_%H%M%S}.log")
    tee = TeeWriter(log_path)
    sys.stdout = tee

    print("=" * 60)
    print("  COPPER MINE REAL OPTIONS VALUATION")
    print(f"  Mine: {ANNUAL_PRODUCTION_KT} kt/year, {MINE_LIFE_YEARS} year life")
    print(f"  Spot: ${SPOT_PRICE:,}/t | AISC: ${AISC:,}/t | Vol: {PRICE_VOL:.0%}")
    print(f"  Shutdown: ${SHUTDOWN_COST / 1e6:.0f}M | Restart: ${RESTART_COST / 1e6:.0f}M")
    print(f"  Discount rate: {DISCOUNT_RATE:.0%} | Paths: {N_PATHS:,}")
    print(f"  Run: {datetime.now():%Y-%m-%d %H:%M}")
    print("=" * 60)

    # Step 1: Simulate price & cost paths
    _log_section("Simulate Price & Cost Paths", 1)
    from price_models import simulate_gbm_mean_reverting
    sim = simulate_gbm_mean_reverting()
    print(f"  Paths: {sim.n_paths:,} x {sim.n_steps} steps ({MINE_LIFE_YEARS} years)")
    print(f"  Price range: ${sim.price_paths.min():,.0f} - ${sim.price_paths.max():,.0f}")
    print(f"  Mean terminal price: ${sim.price_paths[:, -1].mean():,.0f}")
    print(f"  Cost range: ${sim.cost_paths.min():,.0f} - ${sim.cost_paths.max():,.0f}")

    # Step 2: Run all valuations
    _log_section("Run Valuations (NPV, Simple Option, LSMC)", 2)
    from valuation import run_all_valuations
    results = run_all_valuations(sim)

    # Step 3: Summary table
    _log_section("Valuation Summary", 3)
    print(f"  {'Method':<20} {'Value ($M)':>12} {'$/t Reserves':>14} {'Premium':>10} {'Premium %':>10}")
    print(f"  {'-' * 66}")
    for name, r in results.items():
        print(f"  {name:<20} ${r.value / 1e6:>10,.0f}M  ${r.value_per_tonne:>12,.0f}  "
              f"${r.optionality_premium / 1e6:>8,.0f}M  {r.optionality_premium_pct:>8.1f}%")

    print(f"\n  Key Takeaway:")
    lsmc = results["lsmc"]
    npv = results["static_npv"]
    print(f"  The real option value is ${lsmc.optionality_premium / 1e6:,.0f}M "
          f"({lsmc.optionality_premium_pct:.1f}%) above static NPV.")
    print(f"  This represents the value of management flexibility to shut/restart.")

    # Step 4: Sensitivity analysis
    _log_section("Sensitivity Analysis", 4)
    from sensitivity import run_all_sensitivities
    sensitivities = run_all_sensitivities(n_paths=2000)

    # Step 5: Charts
    _log_section("Generate Visualizations", 5)
    from visualize import generate_all_charts
    generate_all_charts(sim, results, sensitivities)

    # Step 6: Export
    _log_section("Export", 6)
    import pandas as pd

    summary = pd.DataFrame([{
        "method": r.method,
        "value_M": r.value / 1e6,
        "value_per_tonne": r.value_per_tonne,
        "premium_M": r.optionality_premium / 1e6,
        "premium_pct": r.optionality_premium_pct,
    } for r in results.values()])
    summary_path = os.path.join(REPORT_DIR, "ro_valuation_summary.csv")
    summary.to_csv(summary_path, index=False)
    print(f"  Saved {summary_path}")

    for name, df in sensitivities.items():
        path = os.path.join(REPORT_DIR, f"ro_sensitivity_{name}.csv")
        df.to_csv(path, index=False)
        print(f"  Saved {path}")

    elapsed = time.time() - t0
    print(f"\n{'=' * 60}")
    print(f"  Pipeline complete in {elapsed:.1f}s")
    print(f"{'=' * 60}")

    sys.stdout = sys.__stdout__
    tee.close()


if __name__ == "__main__":
    main()
