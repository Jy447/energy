"""
Mine Real Options Valuation — Configuration

Models a copper mine with flexibility to:
  1. Temporarily SHUT DOWN when price < operating cost
  2. RESTART when price recovers above restart threshold
  3. ABANDON permanently if price stays low for extended period

The option value = Real Option Value - Static NPV
This premium represents the value of management flexibility.

Reference: Smith (2005) "Alternative Approaches for Solving Real Options Problems"
"""
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RO_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "data")
CACHE_DIR = os.path.join(DATA_DIR, "cache")
REPORT_DIR = os.path.join(DATA_DIR, "reports")

for d in [CACHE_DIR, REPORT_DIR]:
    os.makedirs(d, exist_ok=True)

# ── Mine Parameters ──────────────────────────────────────────────────────────
MINE_LIFE_YEARS = 15                   # Total mine life
ANNUAL_PRODUCTION_KT = 100             # 100 kt/year copper cathode
TOTAL_RESERVES_KT = MINE_LIFE_YEARS * ANNUAL_PRODUCTION_KT

# ── Cost Structure ($/tonne of copper) ───────────────────────────────────────
CASH_COST_BASE = 5_500                 # C1 cash cost (mining + processing)
SUSTAINING_CAPEX = 800                 # Sustaining capital per tonne
AISC = CASH_COST_BASE + SUSTAINING_CAPEX  # All-in sustaining cost
SHUTDOWN_COST = 50_000_000             # One-time cost to shut down ($50M)
RESTART_COST = 80_000_000              # One-time cost to restart ($80M)
ABANDON_COST = 200_000_000             # Closure + remediation ($200M)
CARE_MAINTENANCE_ANNUAL = 20_000_000   # Annual care & maintenance when shut ($20M/yr)

# ── Price Process (Geometric Brownian Motion with mean reversion) ────────────
# Copper price follows: dS = kappa*(theta - ln(S))*S*dt + sigma*S*dW
# For simplicity, use GBM: dS/S = mu*dt + sigma*dW
SPOT_PRICE = 9_500                     # Current copper price ($/tonne)
PRICE_DRIFT = 0.02                     # 2% annual drift (long-term real appreciation)
PRICE_VOL = 0.22                       # 22% annual volatility
MEAN_REVERSION_SPEED = 0.15            # For Ornstein-Uhlenbeck variant

# ── Cost Process (mean-reverting) ────────────────────────────────────────────
# Operating cost follows: dC = kappa_c*(theta_c - C)*dt + sigma_c*dW_c
COST_MEAN = CASH_COST_BASE             # Long-run mean cost
COST_VOL = 0.08                        # 8% annual vol on costs
COST_MEAN_REVERSION = 0.30             # Faster mean reversion than price
COST_PRICE_CORR = 0.3                  # Positive: energy costs rise with commodity boom

# ── Decision Thresholds ──────────────────────────────────────────────────────
SHUTDOWN_TRIGGER_MONTHS = 6            # Shut down after 6 months of losses
RESTART_MARGIN_THRESHOLD = 500         # Restart when margin > $500/t for 3 months
ABANDON_YEARS_SHUTDOWN = 3             # Abandon if shut for 3+ consecutive years

# ── Financial Parameters ─────────────────────────────────────────────────────
DISCOUNT_RATE = 0.10                   # 10% real discount rate (mining industry standard)
RISK_FREE_RATE = 0.045                 # For option pricing
TAX_RATE = 0.30                        # Corporate tax rate
ROYALTY_RATE = 0.05                    # Government royalty on revenue

# ── Monte Carlo ──────────────────────────────────────────────────────────────
N_PATHS = 10_000
N_STEPS_PER_YEAR = 12                  # Monthly steps
N_STEPS = MINE_LIFE_YEARS * N_STEPS_PER_YEAR
LSMC_BASIS_DEGREE = 3                 # Polynomial degree for LSMC regression
SEED = 42

# ── Display ──────────────────────────────────────────────────────────────────
FIG_WIDTH = 14
FIG_HEIGHT = 8
DPI = 150
