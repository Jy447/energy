"""
Energy Macro-Causal Verification Projects — Shared Configuration
================================================================
Verifies 5 thesis points:
  1. Capital rotation: US Treasury -> Gold/Metals
  2. Sanctions -> Heavy crude supply distortion -> petrochemical chain
  3. Weather -> Natural gas demand
  4. China anti-deflation policy -> commodity prices
  5. China export controls -> metal prices
"""
import os

# -- Paths -------------------------------------------------------------
BASE = "C:/Users/sunAr/Documents/sunArise/quant/commodity"
ENERGY_DIR = os.path.join(BASE, "energy")
DATA_DIR = os.path.join(ENERGY_DIR, "data")
CACHE_DIR = os.path.join(DATA_DIR, "cache")
REPORT_DIR = os.path.join(DATA_DIR, "reports")

for d in [DATA_DIR, CACHE_DIR, REPORT_DIR]:
    os.makedirs(d, exist_ok=True)

# -- API Keys ----------------------------------------------------------
FRED_API_KEY = os.environ.get("FRED_API_KEY", "3d7bea51bcf44e946d0d3f7cf2d47b33")

# -- Date Range --------------------------------------------------------
START_DATE = "2010-01-01"
END_DATE = "2026-03-31"
OOS_SPLIT = "2022-01-01"  # out-of-sample starts here

# -- Yahoo Finance Tickers ---------------------------------------------
TICKERS = {
    # Commodities
    "gold":       "GC=F",
    "silver":     "SI=F",
    "copper":     "HG=F",
    "aluminum":   "ALI=F",    # COMEX aluminum (limited history)
    "wti":        "CL=F",
    "brent":      "BZ=F",
    "natgas":     "NG=F",
    "rbob":       "RB=F",     # gasoline
    "heating_oil":"HO=F",     # heating oil / diesel proxy
    "platinum":   "PL=F",
    "palladium":  "PA=F",
    # tin: no reliable Yahoo ticker for tin futures

    # Equity / ETF proxies
    "dxy":        "DX-Y.NYB",  # US Dollar Index
    "spy":        "SPY",
    "eem":        "EEM",       # EM equities
    "fxi":        "FXI",       # China large cap
    "copx":       "COPX",      # copper miners
    "lit":        "LIT",       # lithium & battery
    "xle":        "XLE",       # energy sector
    "gdx":        "GDX",       # gold miners
}

# -- FRED Series -------------------------------------------------------
FRED_SERIES = {
    # US Rates & Bonds
    "DGS10":       "US 10Y Treasury",
    "DGS2":        "US 2Y Treasury",
    "DGS30":       "US 30Y Treasury",
    "DFII10":      "10Y Real Yield (TIPS)",
    "T10YIE":      "10Y Breakeven Inflation",
    "T10Y2Y":      "10Y-2Y Yield Spread",
    "DFF":         "Fed Funds Rate",

    # Dollar & Liquidity
    "DTWEXBGS":    "Trade-Weighted Dollar",
    "M2SL":        "M2 Money Supply",
    "WALCL":       "Fed Balance Sheet",

    # Credit
    "BAMLH0A0HYM2":"HY OAS Spread",
    "BAMLC0A0CM":  "IG OAS Spread",
    "TEDRATE":     "TED Spread",

    # Volatility
    "VIXCLS":      "VIX",

    # Energy prices (backup from FRED)
    "DCOILWTICO":  "WTI Crude",
    "DCOILBRENTEU":"Brent Crude",
    "DHHNGSP":     "Henry Hub Natural Gas",

    # Macro activity
    "INDPRO":      "Industrial Production",
    "MANEMP":      "Manufacturing Employment",
    "HOUST":       "Housing Starts",
    "TOTALSA":     "Vehicle Sales",

    # Inflation
    "CPIAUCSL":    "CPI",
    "PPIACO":      "PPI All Commodities",

    # China
    "CHNPRINTO01IXPYM": "China Industrial Production",
    "CHNLOLITONOSTSAM": "China OECD CLI",
    "MYAGM2CNM189N":    "China M2",

    # Policy uncertainty
    "USEPUINDXD":  "Econ Policy Uncertainty",
}

# -- Sanctions Event Dates ---------------------------------------------
# Major US sanctions announcements affecting oil supply
SANCTIONS_EVENTS = {
    # Iran
    "2018-05-08": "Trump withdraws from JCPOA",
    "2018-11-05": "Iran oil sanctions reimposed (full)",
    "2019-04-22": "Iran sanction waivers ended (zero oil exports goal)",
    "2020-01-03": "Soleimani assassination",
    "2023-10-18": "Iran sanctions tightened post-Hamas attack",
    "2025-02-04": "Trump max pressure 2.0 on Iran",

    # 2026 US-Iran War / Hormuz Crisis
    "2026-02-28": "US-Israel airstrikes on Iran (Op Epic Fury), Khamenei killed",
    "2026-03-01": "Iran retaliates, IRGC attacks merchant vessels in Hormuz",
    "2026-03-04": "IRGC claims control of Strait of Hormuz",
    "2026-03-08": "Brent breaks $100 first time in 4 years",
    "2026-03-10": "Iran lays naval mines in Strait of Hormuz",
    "2026-03-19": "US begins military campaign to reopen Hormuz",
    "2026-03-27": "IRGC formally closes Hormuz to US/Israel-allied vessels",

    # Venezuela
    "2017-08-25": "Venezuela financial sanctions",
    "2019-01-28": "PDVSA sanctions (full oil embargo)",
    "2019-04-12": "Venezuela secondary sanctions tightened",
    "2020-02-18": "Rosneft Trading sanctioned (Venezuela oil)",
    "2024-04-17": "Venezuela oil license revoked",

    # Russia
    "2022-02-24": "Russia invades Ukraine",
    "2022-03-08": "US bans Russian oil imports",
    "2022-12-05": "EU Russian crude embargo + $60 price cap",
    "2023-02-05": "EU Russian product embargo",
}

# -- China Export Control Dates ----------------------------------------
CHINA_EXPORT_CONTROLS = {
    "2023-07-03": "Gallium & Germanium export controls",
    "2023-10-20": "Graphite export controls",
    "2024-06-15": "Antimony export controls",
    "2024-12-03": "Gallium/Germanium/Antimony tightened + Tungsten",
    "2026-01-01": "Silver elevated to strategic material",
}

# -- Analysis Parameters -----------------------------------------------
GRANGER_MAX_LAG = 10
GRANGER_SIGNIFICANCE = 0.01  # strict threshold for commodity data
VAR_MAX_LAGS = 8
EVENT_WINDOW = (-1, 10)       # pre/post event window in trading days
ESTIMATION_WINDOW = (-120, -10)
NEWEY_WEST_LAGS = 10
REGIME_N_STATES = 2
