"""
Copper S/D Balance Sheet — Configuration

All mine-level data, smelter capacities, recovery rates, and demand sector
weights are explicit here so an interviewer can see the assumptions.

Data sources: USGS Mineral Commodity Summaries, ICSG, company annual reports,
LME, SHFE, FRED.
"""
import os

# ── Paths ────────────────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SD_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "data")
CACHE_DIR = os.path.join(DATA_DIR, "cache")
RAW_DIR = os.path.join(DATA_DIR, "raw")
REPORT_DIR = os.path.join(DATA_DIR, "reports")

for d in [CACHE_DIR, RAW_DIR, REPORT_DIR]:
    os.makedirs(d, exist_ok=True)

# ── API Keys ─────────────────────────────────────────────────────────────────
FRED_API_KEY = os.environ.get("FRED_API_KEY", "3d7bea51bcf44e946d0d3f7cf2d47b33")
YAHOO_COPPER_TICKER = "HG=F"

# ── Time Range ───────────────────────────────────────────────────────────────
HISTORY_START = "2005-01-01"
HISTORY_END = None  # Current date

# ── Top Copper Mines (annual capacity in kt, 2024/2025 estimates) ────────────
# Sources: USGS MCS 2025, company reports, S&P Global
TOP_MINES = {
    "Escondida": {
        "country": "Chile", "capacity_kt": 1200, "owner": "BHP",
        "type": "open_pit", "byproducts": ["gold", "silver"],
    },
    "Grasberg": {
        "country": "Indonesia", "capacity_kt": 800, "owner": "Freeport-McMoRan",
        "type": "underground", "byproducts": ["gold", "silver"],
    },
    "Collahuasi": {
        "country": "Chile", "capacity_kt": 600, "owner": "Glencore/Anglo American",
        "type": "open_pit", "byproducts": ["molybdenum"],
    },
    "Cerro Verde": {
        "country": "Peru", "capacity_kt": 500, "owner": "Freeport-McMoRan",
        "type": "open_pit", "byproducts": ["molybdenum"],
    },
    "Buenavista (Cananea)": {
        "country": "Mexico", "capacity_kt": 480, "owner": "Southern Copper",
        "type": "open_pit", "byproducts": ["molybdenum", "silver"],
    },
    "Antamina": {
        "country": "Peru", "capacity_kt": 450, "owner": "BHP/Glencore/Teck",
        "type": "open_pit", "byproducts": ["zinc", "molybdenum", "silver"],
    },
    "Las Bambas": {
        "country": "Peru", "capacity_kt": 400, "owner": "MMG (China Minmetals)",
        "type": "open_pit", "byproducts": ["gold", "silver"],
    },
    "Kamoa-Kakula": {
        "country": "DRC", "capacity_kt": 400, "owner": "Ivanhoe/Zijin Mining",
        "type": "underground", "byproducts": [],
    },
    "Radomiro Tomic": {
        "country": "Chile", "capacity_kt": 350, "owner": "Codelco",
        "type": "open_pit", "byproducts": ["molybdenum"],
    },
    "El Teniente": {
        "country": "Chile", "capacity_kt": 340, "owner": "Codelco",
        "type": "underground", "byproducts": ["molybdenum"],
    },
    "Chuquicamata": {
        "country": "Chile", "capacity_kt": 330, "owner": "Codelco",
        "type": "underground", "byproducts": ["molybdenum", "gold"],
    },
    "Kansanshi": {
        "country": "Zambia", "capacity_kt": 250, "owner": "First Quantum",
        "type": "open_pit", "byproducts": ["gold"],
    },
    "Olympic Dam": {
        "country": "Australia", "capacity_kt": 200, "owner": "BHP",
        "type": "underground", "byproducts": ["uranium", "gold", "silver"],
    },
    "Oyu Tolgoi": {
        "country": "Mongolia", "capacity_kt": 200, "owner": "Rio Tinto",
        "type": "underground", "byproducts": ["gold", "silver"],
    },
    "Sentinel": {
        "country": "Zambia", "capacity_kt": 250, "owner": "First Quantum",
        "type": "open_pit", "byproducts": [],
    },
    "Morenci": {
        "country": "USA", "capacity_kt": 220, "owner": "Freeport-McMoRan",
        "type": "open_pit", "byproducts": [],  # SX-EW
    },
    "Toquepala": {
        "country": "Peru", "capacity_kt": 210, "owner": "Southern Copper",
        "type": "open_pit", "byproducts": ["molybdenum"],
    },
    "Prominent Hill": {
        "country": "Australia", "capacity_kt": 130, "owner": "BHP",
        "type": "underground", "byproducts": ["gold"],
    },
    "Constancia": {
        "country": "Peru", "capacity_kt": 120, "owner": "Hudbay",
        "type": "open_pit", "byproducts": ["molybdenum", "gold", "silver"],
    },
    "Quebrada Blanca Phase 2": {
        "country": "Chile", "capacity_kt": 300, "owner": "Teck Resources",
        "type": "open_pit", "byproducts": ["molybdenum"],
    },
}

# Total top-mine capacity for reference
TOTAL_TOP_MINE_CAPACITY_KT = sum(m["capacity_kt"] for m in TOP_MINES.values())
# Global mine production ~22,000-23,000 kt/year; top mines represent ~60%
GLOBAL_MINE_PRODUCTION_KT = 22_500
REST_OF_WORLD_KT = GLOBAL_MINE_PRODUCTION_KT - TOTAL_TOP_MINE_CAPACITY_KT

# ── Mine Production by Country (kt/year, 2024 estimates from USGS) ──────────
PRODUCTION_BY_COUNTRY = {
    "Chile": 5_300,
    "Peru": 2_700,
    "DRC": 2_800,
    "China": 1_900,
    "USA": 1_100,
    "Indonesia": 1_000,
    "Russia": 900,
    "Australia": 850,
    "Zambia": 800,
    "Mexico": 750,
    "Kazakhstan": 600,
    "Canada": 550,
    "Poland": 400,
    "Other": 2_850,
}

# ── Industry Chain Parameters ────────────────────────────────────────────────
MINE_RECOVERY_RATE = 0.875             # 85-90% copper recovery from ore
CONCENTRATE_CU_GRADE = 0.28            # ~28% Cu content in concentrate
SMELTER_RECOVERY_RATE = 0.97           # ~97% Cu recovery in smelting
SX_EW_SHARE = 0.18                     # ~18% of mine production via SX-EW
SCRAP_SHARE_OF_REFINED = 0.16          # ~16% of refined output from scrap
DISRUPTION_ALLOWANCE = 0.05            # 5% average annual disruption

# Scrap price elasticity: higher prices bring more scrap to market
SCRAP_BASE_KT = 4_000                  # Base scrap supply (kt/year)
SCRAP_PRICE_ELASTICITY = 0.3           # 30% scrap increase per 100% price increase

# ── Smelter Capacity (kt refined copper/year by region, 2024) ────────────────
SMELTER_CAPACITY = {
    "China": 12_500,                   # Dominant smelting region
    "Japan": 1_500,
    "Chile": 1_800,
    "India": 1_000,
    "EU": 2_500,
    "USA": 1_000,
    "Russia": 900,
    "ROW": 3_000,
}
TOTAL_SMELTER_CAPACITY = sum(SMELTER_CAPACITY.values())
BASE_UTILIZATION = 0.82                # Long-run average smelter utilization

# TC/RC: Treatment Charge ($/tonne concentrate) + Refining Charge (cents/lb Cu)
# High TC/RC = ample concentrate, good for smelters
# Low TC/RC = tight concentrate market, bad for smelters
TCRC_BENCHMARK = {
    # Sources: CRU, Wood Mackenzie, public smelter contract announcements
    2005: {"TC": 85.00, "RC": 8.50},
    2006: {"TC": 95.00, "RC": 9.50},   # Surplus concentrate
    2007: {"TC": 60.00, "RC": 6.00},   # Tightening
    2008: {"TC": 47.20, "RC": 4.72},   # Tight market pre-crisis
    2009: {"TC": 75.00, "RC": 7.50},   # Crisis freed up concentrate
    2010: {"TC": 46.50, "RC": 4.65},   # Tight again
    2011: {"TC": 56.00, "RC": 5.60},
    2012: {"TC": 63.50, "RC": 6.35},
    2013: {"TC": 70.00, "RC": 7.00},   # Concentrate surplus building
    2014: {"TC": 92.00, "RC": 9.20},   # Large surplus
    2015: {"TC": 107.00, "RC": 10.70}, # Peak surplus
    2016: {"TC": 97.35, "RC": 9.735},
    2017: {"TC": 92.50, "RC": 9.25},
    2018: {"TC": 82.25, "RC": 8.225},
    2019: {"TC": 80.80, "RC": 8.08},
    2020: {"TC": 62.00, "RC": 6.20},
    2021: {"TC": 59.50, "RC": 5.95},
    2022: {"TC": 65.00, "RC": 6.50},
    2023: {"TC": 88.00, "RC": 8.80},
    2024: {"TC": 80.00, "RC": 8.00},
    2025: {"TC": 21.25, "RC": 2.125},  # Historic low — extremely tight concentrate
}

# ── Demand Sectors (global copper consumption breakdown) ─────────────────────
DEMAND_SECTORS = {
    "electrical_grid": 0.31,           # Power generation, transmission, distribution
    "construction": 0.28,              # Wiring, plumbing, roofing
    "transport": 0.12,                 # Automotive, EV, rail
    "consumer_goods": 0.11,            # Electronics, appliances
    "industrial_machinery": 0.11,      # Motors, heat exchangers
    "other": 0.07,
}

# Global refined copper demand (kt/year)
GLOBAL_DEMAND_KT = 26_000              # 2024 estimate (ICSG)

# ── Demand Growth Drivers ────────────────────────────────────────────────────
# Each sector has a macro proxy from FRED for YoY growth estimation
DEMAND_PROXIES = {
    "electrical_grid": {
        "fred_series": "INDPRO",       # Industrial production index
        "description": "US Industrial Production (proxy for global grid investment)",
        "elasticity": 1.2,             # Copper demand grows 1.2x IP growth
    },
    "construction": {
        "fred_series": "HOUST",        # Housing starts
        "description": "US Housing Starts (proxy for construction demand)",
        "elasticity": 0.8,
    },
    "transport": {
        "fred_series": "TOTALSA",      # Total vehicle sales
        "description": "US Total Vehicle Sales (proxy, EV adds ~3x copper/car)",
        "elasticity": 1.5,             # Higher elasticity due to EV transition
    },
    "consumer_goods": {
        "fred_series": "INDPRO",
        "description": "Industrial Production (proxy for consumer electronics)",
        "elasticity": 0.6,
    },
    "industrial_machinery": {
        "fred_series": "INDPRO",
        "description": "Industrial Production",
        "elasticity": 1.0,
    },
    "other": {
        "fred_series": "INDPRO",
        "description": "Industrial Production",
        "elasticity": 0.5,
    },
}

# ── FRED Macro Series ────────────────────────────────────────────────────────
FRED_SERIES = {
    # Demand proxies
    "INDPRO": "industrial_production",
    "HOUST": "housing_starts",
    "TOTALSA": "vehicle_sales",
    # China indicators
    "MPMICNMA669S": "china_pmi_mfg",
    # Financial conditions
    "DGS10": "us_10y_yield",
    "DTWEXBGS": "trade_weighted_usd",
    "T10Y2Y": "yield_curve_10y2y",
    # Energy (cost driver for smelters)
    "DCOILWTICO": "wti_crude",
    # Inflation
    "CPIAUCSL": "cpi_all_urban",
}

# ── Inventory Sources ────────────────────────────────────────────────────────
# Exchange-reported inventories (publicly available)
INVENTORY_SOURCES = {
    "LME": {
        "description": "London Metal Exchange warehouse stocks",
        "frequency": "daily",
        "unit": "tonnes",
    },
    "SHFE": {
        "description": "Shanghai Futures Exchange copper inventory",
        "frequency": "weekly",
        "unit": "tonnes",
    },
    "COMEX": {
        "description": "COMEX (CME) copper warehouse stocks",
        "frequency": "daily",
        "unit": "short_tons",  # Need to convert to metric tonnes
    },
}

SHORT_TON_TO_MT = 0.9072

# ── Display ──────────────────────────────────────────────────────────────────
PLOT_STYLE = "seaborn-v0_8-whitegrid"
FIG_WIDTH = 14
FIG_HEIGHT = 8
DPI = 150
