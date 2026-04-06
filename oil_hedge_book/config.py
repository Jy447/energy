"""
Oil Hedge Book — Configuration
Models a mid-size oil producer's hedge program (WTI & Brent).
"""
import os

# ── Paths ────────────────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OIL_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "data")
CACHE_DIR = os.path.join(DATA_DIR, "cache")
RAW_DIR = os.path.join(DATA_DIR, "raw")
REPORT_DIR = os.path.join(DATA_DIR, "reports", "oil")

for d in [CACHE_DIR, RAW_DIR, REPORT_DIR]:
    os.makedirs(d, exist_ok=True)

# ── Oil Futures Tickers (Yahoo Finance) ──────────────────────────────────────
# CL=F  = WTI front-month continuous
# BZ=F  = Brent front-month continuous
# RB=F  = RBOB Gasoline front-month
# HO=F  = Heating Oil front-month
TICKERS = {
    "WTI":          "CL=F",
    "Brent":        "BZ=F",
    "RBOB_Gasoline":"RB=F",
    "Heating_Oil":  "HO=F",
}

HISTORY_PERIOD = "5y"

# ── Producer Parameters ──────────────────────────────────────────────────────
# Mid-size US shale producer
ANNUAL_PRODUCTION_BBL = 10_000_000       # 10M bbl/year (~27,400 bbl/day)
MONTHLY_PRODUCTION_BBL = ANNUAL_PRODUCTION_BBL / 12
BREAKEVEN_PER_BBL = 45.0                 # $/bbl all-in breakeven
TARGET_HEDGE_RATIO = 0.60
MAX_HEDGE_TENOR_MONTHS = 24

# ── Contract Specifications ──────────────────────────────────────────────────
NYMEX_CONTRACT_SIZE_BBL = 1000           # 1 NYMEX WTI lot = 1,000 barrels
ICE_BRENT_CONTRACT_SIZE_BBL = 1000       # 1 ICE Brent lot = 1,000 barrels

# ── Market Parameters ────────────────────────────────────────────────────────
RISK_FREE_RATE = 0.045
WTI_VOL_ANNUAL = 0.30                    # ~30% annualized (higher than copper)
BRENT_VOL_ANNUAL = 0.28
CONVENIENCE_YIELD_WTI = 0.03             # ~3% (varies with inventory)
CONVENIENCE_YIELD_BRENT = 0.025

# ── Hedge Strategy Parameters ────────────────────────────────────────────────
FUTURES_LAYER_RATIOS = {
    (1, 3): 0.80,
    (4, 6): 0.60,
    (7, 12): 0.40,
}

PUT_STRIKE_PCT = 0.90                    # OTM put at 90% of forward
COLLAR_PUT_PCT = 0.90
COLLAR_CALL_PCT = 1.10

ROLLING_HEDGE_MONTHS = [3, 6, 9, 12]
ROLLING_HEDGE_RATIO = 0.60

# ── Crack Spread ─────────────────────────────────────────────────────────────
# 3:2:1 crack spread = (2*Gasoline + 1*Heating Oil - 3*Crude) / 3
# Used by refiners; included here for analysis
CRACK_RATIO_GASOLINE = 2
CRACK_RATIO_HEATING_OIL = 1
CRACK_RATIO_CRUDE = 3
GASOLINE_GAL_PER_BBL = 42.0
HEATING_OIL_GAL_PER_BBL = 42.0

# ── IFRS 9 Hedge Effectiveness ───────────────────────────────────────────────
DOLLAR_OFFSET_LOW = 0.80
DOLLAR_OFFSET_HIGH = 1.25
REGRESSION_R2_MIN = 0.80
REGRESSION_SLOPE_LOW = 0.80
REGRESSION_SLOPE_HIGH = 1.25

# ── Scenario Analysis ────────────────────────────────────────────────────────
SCENARIOS = {
    "base":             {"price_shock": 0.0,  "vol_shock": 0.0,   "label": "Base Case"},
    "crash_20pct":      {"price_shock": -0.20, "vol_shock": 0.30,  "label": "Price Crash -20%"},
    "crash_40pct":      {"price_shock": -0.40, "vol_shock": 0.50,  "label": "Severe Crash -40%"},
    "rally_20pct":      {"price_shock": 0.20,  "vol_shock": 0.05,  "label": "Rally +20%"},
    "sideways_highvol": {"price_shock": 0.0,   "vol_shock": 0.20,  "label": "Sideways High Vol"},
    "gradual_decline":  {"price_shock": -0.10, "vol_shock": -0.05, "label": "Slow Grind -10%"},
}

MC_N_PATHS = 10_000
MC_CONFIDENCE = 0.95

# ── Display ──────────────────────────────────────────────────────────────────
FIG_WIDTH = 14
FIG_HEIGHT = 8
DPI = 150
