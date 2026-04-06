"""
Copper S/D Balance Sheet Pipeline — Main Orchestrator

Usage:
    cd energy/sd_balance
    python run_pipeline.py
"""
import sys
import os
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import REPORT_DIR


class TeeWriter:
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
    log_path = os.path.join(REPORT_DIR, f"sd_run_{datetime.now():%Y%m%d_%H%M%S}.log")
    tee = TeeWriter(log_path)
    sys.stdout = tee

    print("=" * 60)
    print("  COPPER SUPPLY/DEMAND BALANCE SHEET")
    print(f"  Run: {datetime.now():%Y-%m-%d %H:%M}")
    print("=" * 60)

    # ── Step 1: Fetch all data sources ───────────────────────────
    _log_section("Fetch Data Sources", 1)
    from scraper import fetch_all_sources
    raw_data = fetch_all_sources()

    # ── Step 2: Merge into unified dataset ───────────────────────
    _log_section("Merge & Align Data", 2)
    from data_loader import merge_all_sources
    data = merge_all_sources(raw_data)

    # ── Step 3: Build industry chain ─────────────────────────────
    _log_section("Build Industry Chain Model", 3)
    from industry_chain import build_industry_chain
    chain = build_industry_chain(data)

    # ── Step 4: Compute sector demand ────────────────────────────
    _log_section("Compute Sector Demand", 4)
    from balance_sheet import compute_demand_by_sector
    demand_by_sector = compute_demand_by_sector(data)

    print("  Demand by sector (last 12M avg, kt/month):")
    recent = demand_by_sector.tail(12).mean()
    for sector, val in recent.items():
        print(f"    {sector:25s}: {val:.0f} kt/month ({val * 12:.0f} kt/year)")
    print(f"    {'TOTAL':25s}: {recent.sum():.0f} kt/month ({recent.sum() * 12:.0f} kt/year)")

    # ── Step 5: Build balance sheet ──────────────────────────────
    _log_section("Build S/D Balance Sheet", 5)
    from balance_sheet import compute_balance, format_balance_table
    bs = compute_balance(chain, demand_by_sector, data)

    # ── Step 6: Annual balance table ─────────────────────────────
    _log_section("Annual Balance Table", 6)
    annual_table = format_balance_table(bs)
    print(annual_table.to_string(float_format="{:,.0f}".format))

    # ── Step 7: Generate visualizations ──────────────────────────
    _log_section("Generate Visualizations", 7)
    from visualize import generate_all_charts
    generate_all_charts(bs, chain, data)

    # ── Step 8: Export ───────────────────────────────────────────
    _log_section("Export", 8)

    # Save monthly balance sheet
    bs_path = os.path.join(REPORT_DIR, "monthly_balance_sheet.csv")
    bs.monthly_df.to_csv(bs_path)
    print(f"  Saved monthly balance sheet to {bs_path}")

    # Save annual table
    annual_path = os.path.join(REPORT_DIR, "annual_balance_table.csv")
    annual_table.to_csv(annual_path)
    print(f"  Saved annual table to {annual_path}")

    # Save demand by sector
    demand_path = os.path.join(REPORT_DIR, "demand_by_sector.csv")
    demand_by_sector.to_csv(demand_path)
    print(f"  Saved demand by sector to {demand_path}")

    elapsed = time.time() - t0
    print(f"\n{'=' * 60}")
    print(f"  Pipeline complete in {elapsed:.1f}s")
    print(f"  All outputs in: {REPORT_DIR}/")
    print(f"{'=' * 60}")

    sys.stdout = sys.__stdout__
    tee.close()


if __name__ == "__main__":
    main()
