"""
Hedge Book Simulator — Configuration
Models a mid-tier copper mining company's hedge program.
"""
import os

# ── Paths ────────────────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HEDGE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "data")
CACHE_DIR = os.path.join(DATA_DIR, "cache")
RAW_DIR = os.path.join(DATA_DIR, "raw")
REPORT_DIR = os.path.join(DATA_DIR, "reports")

for d in [CACHE_DIR, RAW_DIR, REPORT_DIR]:
    os.makedirs(d, exist_ok=True)

# ── Producer Parameters ──────────────────────────────────────────────────────
ANNUAL_PRODUCTION_MT = 100_000          # 100 kt/year (mid-tier copper mine)
MONTHLY_PRODUCTION_MT = ANNUAL_PRODUCTION_MT / 12
CASH_COST_PER_MT = 5_500.0             # $/tonne all-in sustaining cost (AISC)
TARGET_HEDGE_RATIO = 0.60              # Hedge 60% of next 12 months production
MIN_HEDGE_RATIO = 0.30
MAX_HEDGE_RATIO = 0.80
MAX_HEDGE_TENOR_MONTHS = 24            # Max 2-year forward hedge

# ── Contract Specifications ──────────────────────────────────────────────────
LME_CONTRACT_SIZE_MT = 25              # LME copper lot = 25 tonnes
COMEX_CONTRACT_SIZE_LBS = 25_000       # COMEX HG = 25,000 lbs
LBS_PER_MT = 2204.62                   # Pounds per metric tonne

# ── Market Parameters ────────────────────────────────────────────────────────
RISK_FREE_RATE = 0.045                 # ~4.5% (current US short-term rates)
COPPER_VOL_ANNUAL = 0.22               # ~22% annualized historical vol
CONVENIENCE_YIELD = 0.02               # ~2% (varies with inventory tightness)

# ── Hedge Strategy Parameters ────────────────────────────────────────────────
# Layered futures hedge — hedge ratio by tenor bucket
FUTURES_LAYER_RATIOS = {
    (1, 3): 0.80,                      # Months 1-3: hedge 80%
    (4, 6): 0.60,                      # Months 4-6: hedge 60%
    (7, 12): 0.40,                     # Months 7-12: hedge 40%
}

# Put protection
PUT_STRIKE_PCT = 0.90                  # OTM put at 90% of forward price

# Collar
COLLAR_PUT_PCT = 0.90                  # Floor at 90% of forward
COLLAR_CALL_PCT = 1.10                 # Cap at 110% of forward (initial guess)

# Rolling hedge
ROLLING_HEDGE_MONTHS = [3, 6, 9, 12]   # Roll quarterly
ROLLING_HEDGE_RATIO = 0.60

# ── IFRS 9 Hedge Effectiveness Thresholds ────────────────────────────────────
DOLLAR_OFFSET_LOW = 0.80               # Min ratio for effectiveness
DOLLAR_OFFSET_HIGH = 1.25              # Max ratio for effectiveness
REGRESSION_R2_MIN = 0.80               # Min R-squared
REGRESSION_SLOPE_LOW = 0.80            # Min slope
REGRESSION_SLOPE_HIGH = 1.25           # Max slope

# ── Scenario Analysis ────────────────────────────────────────────────────────
SCENARIOS = {
    "base": {
        "price_shock": 0.0, "vol_shock": 0.0,
        "label": "Base Case",
    },
    "crash_20pct": {
        "price_shock": -0.20, "vol_shock": 0.3,
        "label": "Price Crash -20%",
    },
    "crash_40pct": {
        "price_shock": -0.40, "vol_shock": 0.50,
        "label": "Severe Crash -40%",
    },
    "crash_60pct": {
        "price_shock": -0.60, "vol_shock": 0.80,
        "label": "Catastrophic Crash -60%",
    },
    "crash_80pct": {
        "price_shock": -0.80, "vol_shock": 1,
        "label": "Armageddon Crash -80%",
    },
    "rally_20pct": {
        "price_shock": 0.20, "vol_shock": 0.05,
        "label": "Rally +20%",
    },
    "sideways_highvol": {
        "price_shock": 0.0, "vol_shock": 0.20,
        "label": "Sideways High Vol",
    },
    "gradual_decline": {
        "price_shock": -0.10, "vol_shock": -0.05,
        "label": "Slow Grind -10%",
    },
}

# Monte Carlo
MC_N_PATHS = 10_000
MC_CONFIDENCE = 0.95

# ── Data Sources ─────────────────────────────────────────────────────────────
YAHOO_COPPER_TICKER = "HG=F"
YAHOO_HISTORY_PERIOD = "5y"
FRED_RATE_SERIES = "DGS3MO"            # 3-month treasury for discounting
FRED_API_KEY = os.environ.get("FRED_API_KEY", "")

# ── Display ──────────────────────────────────────────────────────────────────
PLOT_STYLE = "seaborn-v0_8-whitegrid"
FIG_WIDTH = 14
FIG_HEIGHT = 8
DPI = 150
