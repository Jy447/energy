# Commodity & Energy Market Analytics

End-to-end quantitative analysis framework for commodity markets, covering hedging, risk management, supply-demand fundamentals, real options valuation, and econometric analysis across energy and metals.

---

## Project Structure

```
energy/
├── hedge_book/              # Copper producer hedge book simulator
├── oil_hedge_book/          # Oil (WTI/Brent) forward curves & spread analysis
├── sd_balance/              # Copper supply/demand balance sheet & industry chain
├── real_options/            # Mine valuation: static NPV vs LSMC real options
├── options_analytics/       # Commodity options volatility analysis
├── lme_warehouse/           # LME warehouse inventory & spread trading signals
├── logistics_optim/         # Copper concentrate logistics optimization (LP)
├── shipping_flows/          # Iron ore shipping cargo flow tracking
├── 01_carry_factor.py       # Cross-sectional carry (roll yield) factor
├── 02_granger_causality.py  # Macro-causal chain testing
├── 03_event_study.py        # Sanctions & export controls impact
├── 04_var_impulse_response.py  # VAR / IRF / FEVD analysis
├── 05_regime_switching.py   # Markov regime-switching models
├── 06_china_policy_impact.py   # China policy Diff-in-Diff & factor model
├── config.py                # Global configuration
├── data_loader.py           # Data fetching & caching
├── run_all.py               # Run all 6 econometric analyses
└── data/reports/            # Output charts & CSV results
```

---

## Modules

### Hedge Book Simulator (`hedge_book/`)

Simulates a copper mining company's hedge program with full mark-to-market and IFRS 9/ASC 815 hedge accounting compliance testing.

- **Forward Curve Construction**: Bootstrap + cubic spline interpolation from observed futures prices, with cost-of-carry extrapolation. Computes carry, implied convenience yield, contango/backwardation classification.
- **4 Hedge Strategies**: Layered futures (80%/60%/40% declining ratio by tenor), protective put (Black-76 pricing), zero-cost collar (Brent root-finding for zero net premium), rolling quarterly hedge.
- **Mark-to-Market Engine**: Daily MTM for futures, options, and collars. Tracks unrealized/realized P&L, effective selling price, operating margin.
- **Hedge Effectiveness Testing**: Dollar offset method (ratio in [0.80, 1.25]) and regression method (R^2 >= 0.80, |slope| in [0.80, 1.25]) per IFRS 9/ASC 815.
- **Scenario Analysis & VaR**: 6 price scenarios (base, crash, rally, sideways, slow decline) x 4 strategies. Monte Carlo VaR/CVaR at 95%/99% confidence (10,000 GBM paths).

```bash
cd hedge_book && python run_hedge.py
```

### Oil Forward Curves & Spreads (`oil_hedge_book/`)

Fetches real WTI and Brent futures term structure from CME/NYMEX and builds forward curves with spread analysis.

- **Real Futures Strip**: Downloads actual contract settlement prices across the full term structure (CLK26, CLM26, ... CLZ27 for WTI; BZ contracts for Brent).
- **Forward Curve**: Cubic spline through observed contracts, cost-of-carry extrapolation beyond last observable tenor.
- **WTI-Brent Spread**: Historical spread with z-score for mean-reversion signals.
- **3:2:1 Crack Spread**: Refiner margin = (2 x Gasoline + 1 x Heating Oil - 3 x Crude) / 3. Tracks historical percentile rank.
- **Roll Yield Analysis**: Monthly roll yield by tenor — shows carry earned/paid at each point on the curve.

```bash
cd oil_hedge_book && python run_oil.py
```

### Supply/Demand Balance Sheet (`sd_balance/`)

Fundamental copper S/D balance model tracking the full industry chain.

- **Industry Chain**: Mine ore -> concentrator (grade x recovery) -> concentrate -> smelter (capacity-constrained) -> refined cathode. Parallel SX-EW path. Price-elastic scrap supply.
- **TC/RC Indicator**: Treatment/refining charges as concentrate market tightness signal. High TC/RC = ample concentrate, low TC/RC = smelters competing for feed.
- **Demand Model**: Sector-level decomposition (construction, electrical, transport, consumer goods, industrial machinery) driven by macro proxies.
- **Balance Sheet**: Monthly surplus/deficit vs visible inventory (LME + SHFE + bonded warehouses). Gap analysis identifies hidden/unreported stocks.
- **Data**: Automated scraper for public mining company production reports.

```bash
cd sd_balance && python run_pipeline.py
```

### Mine Real Options Valuation (`real_options/`)

Values a copper mine under price uncertainty using three approaches.

- **Static NPV**: Mine runs continuously regardless of price — no management flexibility.
- **Simple Option**: Rule-based shutdown when margin < 0, restart when margin > AISC + threshold.
- **LSMC Real Option**: Longstaff-Schwartz backward induction. Regresses continuation value on state variables (price, price^2, margin, cost) with polynomial basis. Optimal policy: continue, shut down, restart, or abandon at each time step with switching costs.
- **Price Model**: Copper as GBM with mean-reverting operating cost (Ornstein-Uhlenbeck). 10,000 Monte Carlo paths over 15-year mine life.
- **Sensitivity**: Tornado analysis across volatility, discount rate, and AISC.

```bash
cd real_options && python run_valuation.py
```

### Options Volatility Analytics (`options_analytics/`)

Commodity options volatility toolkit.

- **Historical Vol Cone**: Realized volatility at 7 windows (5d to 252d) with percentile bands.
- **Implied Vol Surface**: Synthetic surface from Black-76 with calibrated skew across moneyness and expiry.
- **Term Structure**: How vol varies with expiry.
- **Skew Analysis**: Commodity-specific negative skew (producer hedging flow).
- **Vol-of-Vol**: Volatility clustering detection.

```bash
cd options_analytics && python run_analytics.py
```

### LME Warehouse & Spread Trading (`lme_warehouse/`)

Builds spread trading signals from LME warehouse stock dynamics for the copper cash-3M spread.

- **Inventory Momentum**: 5-day change in LME on-warrant stocks.
- **Warrant Cancellation Rate**: >30% cancelled = imminent draws = tightness signal.
- **Spread Z-Score**: 60-day rolling z-score of cash-3M spread for mean-reversion.
- **Combined Signal**: Weighted average with vol-targeted position sizing.

```bash
cd lme_warehouse && python run_analysis.py
```

### Logistics Optimization (`logistics_optim/`)

Linear programming model for routing copper concentrate from mines to ports to smelters.

- **Network**: 4 mines (Escondida, Cerro Verde, Grasberg, Kamoa-Kakula), 4 transit ports, 4 smelter destinations.
- **Objective**: Minimize total transport + processing cost subject to supply capacity, smelter demand, and port throughput constraints.
- **Solver**: scipy.optimize.linprog (simplex/interior-point).

```bash
cd logistics_optim && python run_optimization.py
```

### Shipping Flow Tracking (`shipping_flows/`)

Tracks iron ore shipments from Australia/Brazil to China and correlates with SGX iron ore futures.

- **AIS Vessel Tracking**: Capesize vessel movements between loading ports (Port Hedland, Dampier, Tubarao) and discharge ports (Qingdao, Rizhao, Caofeidian).
- **Signal Logic**: More ships loading = more supply arriving = bearish. Port congestion at China = strong demand = bullish.
- **Voyage Analytics**: ~12 days Australia-China, ~40 days Brazil-China.

```bash
cd shipping_flows && python run_tracking.py
```

### Econometric Analysis Suite (`01-06_*.py`)

Six systematic studies on commodity price transmission and regime dependence.

| # | Analysis | Method | Key Finding |
|---|----------|--------|-------------|
| 01 | Carry Factor | Cross-sectional roll yield, 9 futures, vol-targeted | Sharpe ~0.4-0.6 full sample |
| 02 | Granger Causality | 5 causal chains, ADF + BIC lag, p < 0.01 | China -> copper and DXY -> gold strongest |
| 03 | Event Study | Sanctions (Iran/Venezuela/Russia), market model CAR | WTI: +3-8% CAR around sanctions |
| 04 | VAR / IRF / FEVD | 4 systems, orthogonalized IRFs, 95% CI | 25-35% of copper variance from DXY + VIX |
| 05 | Regime Switching | MS-Regression, HMM, MS-AR | Stress correlations spike 40-60% |
| 06 | China Policy | Diff-in-Diff, synthetic counterfactual, factor model | Copper has highest China beta (~0.3-0.5) |

```bash
python run_all.py
```

---

## Quick Start

```bash
# Install dependencies
pip install numpy pandas scipy statsmodels hmmlearn yfinance matplotlib scikit-learn

# Run individual modules
cd hedge_book && python run_hedge.py
cd oil_hedge_book && python run_oil.py
cd sd_balance && python run_pipeline.py
cd real_options && python run_valuation.py
cd options_analytics && python run_analytics.py
cd lme_warehouse && python run_analysis.py
cd logistics_optim && python run_optimization.py
cd shipping_flows && python run_tracking.py

# Run all econometric analyses
python run_all.py
```

All outputs (charts, CSV, logs) are saved to `data/reports/`.

---

## Key Methods & Models

- **Pricing**: Black-76 (commodity options on futures), cost-of-carry forward curves
- **Risk**: Mark-to-Market, VaR/CVaR (Monte Carlo), scenario analysis, Greeks (delta/gamma/vega/theta)
- **Hedge Accounting**: IFRS 9 / ASC 815 effectiveness testing (dollar offset + regression)
- **Valuation**: Longstaff-Schwartz Monte Carlo (LSMC) real options
- **Econometrics**: VAR/IRF/FEVD, Granger causality (Newey-West HAC), event study (CAR), Markov regime-switching (MS-Regression, HMM), Diff-in-Diff with synthetic counterfactual
- **Optimization**: Linear programming (logistics routing)

---

## Tech Stack

Python (pandas, NumPy, scipy, statsmodels, hmmlearn, yfinance, matplotlib, scikit-learn)
