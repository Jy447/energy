"""
LME Warehouse Inventory Analysis & Spread Trading

Key concepts:
  - LME warehouse stocks: metal physically stored in LME-approved warehouses
  - Warrant: receipt for metal in an LME warehouse (deliverable against futures)
  - Cancelled warrant: metal earmarked for withdrawal (signals physical demand)
  - Cash-3M spread (backwardation/contango): drives spread trading P&L
  - Tom-Next (TN) spread: overnight carry cost
  - Lending/borrowing: time spread positions

Spread Trading 101:
  When inventories DROP + warrants get cancelled = physical tightness
  -> Cash price rises faster than 3M price
  -> Cash-3M spread goes into BACKWARDATION (cash > 3M)
  -> Signal: go LONG the spread (buy cash, sell 3M)

  When inventories BUILD + no cancellations = surplus
  -> Cash-3M spread goes into CONTANGO (cash < 3M)
  -> Signal: go SHORT the spread (sell cash, buy 3M)
"""
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LME_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "data")
CACHE_DIR = os.path.join(DATA_DIR, "cache")
RAW_DIR = os.path.join(DATA_DIR, "raw")
REPORT_DIR = os.path.join(DATA_DIR, "reports")
for d in [CACHE_DIR, RAW_DIR, REPORT_DIR]:
    os.makedirs(d, exist_ok=True)

# LME warehouse locations (major ones for copper)
LME_WAREHOUSES = {
    "Asia": ["Busan", "Johor", "Kaohsiung", "Singapore", "Port Klang"],
    "Europe": ["Rotterdam", "Antwerp", "Hamburg", "Vlissingen", "Trieste"],
    "Americas": ["New Orleans", "Baltimore", "Mobile", "Chicago"],
}

# LME contract specs
LME_COPPER_LOT = 25               # tonnes per lot
LME_COPPER_GRADE = "Grade A"      # min 99.99% Cu cathode
LME_SETTLEMENT_MONTHS = [3, 15, 27]  # Prompt dates: 3M, 15M, 27M

# Spread trading parameters
CASH_3M_SIGNAL_WINDOW = 20        # Rolling window for spread z-score
CASH_3M_ENTRY_Z = 1.5             # Enter spread when z-score > 1.5
CASH_3M_EXIT_Z = 0.5              # Exit when z-score reverts to 0.5
INVENTORY_CHANGE_LOOKBACK = 5     # Days for inventory momentum
WARRANT_CANCEL_THRESHOLD = 0.30   # >30% cancelled = tightness signal

# Backtest
SPREAD_POSITION_SIZE_LOTS = 100   # 100 lots = 2,500 tonnes per leg
TRANSACTION_COST_PER_LOT = 2.0    # $/lot per side (commission)
CARRY_COST_BPS = 5                # Daily carry cost in bps (financing)

# Data
LBS_PER_MT = 2204.62
YAHOO_COPPER = "HG=F"
HISTORY_START = "2018-01-01"

FIG_WIDTH = 12
FIG_HEIGHT = 7
DPI = 100
