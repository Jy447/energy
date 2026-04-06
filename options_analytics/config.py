"""
Commodity Options Analytics — Configuration

Builds a volatility surface, analyzes skew, term structure, and Greeks
for copper options. Useful for any trading desk role.
"""
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OA_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "data")
CACHE_DIR = os.path.join(DATA_DIR, "cache")
REPORT_DIR = os.path.join(DATA_DIR, "reports")
for d in [CACHE_DIR, REPORT_DIR]:
    os.makedirs(d, exist_ok=True)

YAHOO_COPPER_TICKER = "HG=F"
RISK_FREE_RATE = 0.045
LBS_PER_MT = 2204.62

# Vol cone parameters
VOL_WINDOWS = [10, 21, 63, 126, 252]   # Trading days
VOL_CONE_PERCENTILES = [5, 25, 50, 75, 95]

# Implied vol surface grid
MONEYNESS_RANGE = [0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20]
EXPIRY_MONTHS = [1, 2, 3, 6, 9, 12]

# Greeks dashboard
GREEK_SPOT_RANGE_PCT = 0.30            # +/- 30% around spot
GREEK_VOL_RANGE = (0.10, 0.40)
GREEK_N_POINTS = 100

FIG_WIDTH = 14
FIG_HEIGHT = 8
DPI = 150
