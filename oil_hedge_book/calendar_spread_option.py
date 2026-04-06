"""
Calendar Spread Option Strategy — Hormuz Crisis
=================================================
Strategy: Buy M1 Put + Buy M12 Call
Bet: M1-M12 spread narrows as crisis resolves

Uses Black-76 model for futures option pricing.
Simulates P&L across scenarios with full Greeks analysis.
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
from scipy.stats import norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import REPORT_DIR

# =============================================================================
# Black-76 Model (standard for futures options)
# =============================================================================

def black76_price(F, K, T, r, sigma, option_type='call'):
    """
    Black-76 futures option pricing.

    Args:
        F: Futures price ($/bbl)
        K: Strike price
        T: Time to expiry (years)
        r: Risk-free rate
        sigma: Implied volatility
        option_type: 'call' or 'put'
    """
    if T <= 0:
        # At expiry
        if option_type == 'call':
            return max(F - K, 0)
        else:
            return max(K - F, 0)

    d1 = (np.log(F / K) + 0.5 * sigma**2 * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    discount = np.exp(-r * T)

    if option_type == 'call':
        return discount * (F * norm.cdf(d1) - K * norm.cdf(d2))
    else:
        return discount * (K * norm.cdf(-d2) - F * norm.cdf(-d1))


def black76_greeks(F, K, T, r, sigma, option_type='call'):
    """
    Compute Greeks for Black-76 futures option.

    Returns dict with: delta, gamma, theta (per day), vega (per 1% vol).
    """
    if T <= 0:
        return {'delta': 0, 'gamma': 0, 'theta': 0, 'vega': 0}

    d1 = (np.log(F / K) + 0.5 * sigma**2 * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    discount = np.exp(-r * T)

    # Delta
    if option_type == 'call':
        delta = discount * norm.cdf(d1)
    else:
        delta = -discount * norm.cdf(-d1)

    # Gamma
    gamma = discount * norm.pdf(d1) / (F * sigma * np.sqrt(T))

    # Theta (per calendar day)
    theta_annual = -F * discount * norm.pdf(d1) * sigma / (2 * np.sqrt(T))
    if option_type == 'call':
        theta_annual += -r * K * discount * norm.cdf(d2)
    else:
        theta_annual += r * K * discount * norm.cdf(-d2)
    theta_daily = theta_annual / 365

    # Vega (per 1% vol move = 0.01)
    vega = F * discount * norm.pdf(d1) * np.sqrt(T) / 100

    return {
        'delta': delta,
        'gamma': gamma,
        'theta': theta_daily,
        'vega': vega,
    }


# =============================================================================
# Calendar Spread Strategy
# =============================================================================

class CalendarSpreadOption:
    """
    Strategy: Buy M1 Put + Buy M12 Call
    Bet on M1-M12 spread narrowing.
    """

    def __init__(self,
                 F1=112.25, K1=105.0, T1=2/12, sigma1=0.65,
                 F12=69.75, K12=75.0, T12=14/12, sigma12=0.40,
                 r=0.043, notional_bbl=10000):
        """
        Args:
            F1: Near-month futures price ($/bbl)
            K1: Put strike (near-month)
            T1: Time to expiry for near-month (years)
            sigma1: Implied vol for near-month
            F12: Far-month futures price
            K12: Call strike (far-month)
            T12: Time to expiry for far-month (years)
            sigma12: Implied vol for far-month
            r: Risk-free rate
            notional_bbl: Number of barrels
        """
        self.F1, self.K1, self.T1, self.sigma1 = F1, K1, T1, sigma1
        self.F12, self.K12, self.T12, self.sigma12 = F12, K12, T12, sigma12
        self.r = r
        self.notional = notional_bbl

        # Initial pricing
        self.put_price = black76_price(F1, K1, T1, r, sigma1, 'put')
        self.call_price = black76_price(F12, K12, T12, r, sigma12, 'call')
        self.total_cost = self.put_price + self.call_price
        self.initial_spread = F1 - F12

        # Initial Greeks
        self.put_greeks = black76_greeks(F1, K1, T1, r, sigma1, 'put')
        self.call_greeks = black76_greeks(F12, K12, T12, r, sigma12, 'call')

    def summary(self):
        """Print strategy summary."""
        print("=" * 65)
        print("CALENDAR SPREAD OPTION STRATEGY")
        print("Buy M1 Put + Buy M12 Call (bet on spread narrowing)")
        print("=" * 65)

        print(f"\n--- Position ---")
        print(f"  M1 Put:  F={self.F1:.2f}  K={self.K1:.2f}  "
              f"T={self.T1*12:.0f}M  IV={self.sigma1:.0%}  "
              f"Price=${self.put_price:.2f}/bbl")
        print(f"  M12 Call: F={self.F12:.2f}  K={self.K12:.2f}  "
              f"T={self.T12*12:.0f}M  IV={self.sigma12:.0%}  "
              f"Price=${self.call_price:.2f}/bbl")
        print(f"  Total cost: ${self.total_cost:.2f}/bbl")
        print(f"  Notional: {self.notional:,} bbl")
        print(f"  Total premium: ${self.total_cost * self.notional:,.0f}")
        print(f"  Current spread (M1-M12): ${self.initial_spread:.2f}")

        print(f"\n--- Greeks (combined) ---")
        for g in ['delta', 'gamma', 'theta', 'vega']:
            put_g = self.put_greeks[g]
            call_g = self.call_greeks[g]
            print(f"  {g:8s}: M1 Put={put_g:+.4f}  M12 Call={call_g:+.4f}  "
                  f"Total={put_g + call_g:+.4f}")

        theta_total = self.put_greeks['theta'] + self.call_greeks['theta']
        print(f"\n  Daily time decay: ${theta_total:.3f}/bbl "
              f"= ${theta_total * self.notional:,.0f}/day total")
        print(f"  Days to break even on theta: "
              f"{abs(self.total_cost / theta_total):.0f} days "
              f"(if nothing moves)")

    def reprice(self, F1_new, F12_new, T1_new, T12_new,
                sigma1_new=None, sigma12_new=None):
        """Reprice after market moves. Returns per-barrel P&L."""
        sigma1_new = sigma1_new or self.sigma1
        sigma12_new = sigma12_new or self.sigma12

        put_new = black76_price(F1_new, self.K1, T1_new, self.r,
                                sigma1_new, 'put')
        call_new = black76_price(F12_new, self.K12, T12_new, self.r,
                                 sigma12_new, 'call')
        pnl = (put_new + call_new) - self.total_cost
        return {
            'put_value': put_new,
            'call_value': call_new,
            'total_value': put_new + call_new,
            'pnl_per_bbl': pnl,
            'pnl_total': pnl * self.notional,
            'spread': F1_new - F12_new,
        }

    def scenario_analysis(self):
        """Run scenario analysis across different outcomes."""
        scenarios = {
            "Crisis resolved (fast)": {
                "F1": 75, "F12": 68, "sigma1": 0.35, "sigma12": 0.30,
                "days": 30,
            },
            "Crisis resolved (slow)": {
                "F1": 90, "F12": 72, "sigma1": 0.45, "sigma12": 0.35,
                "days": 30,
            },
            "No change": {
                "F1": 112, "F12": 70, "sigma1": 0.65, "sigma12": 0.40,
                "days": 30,
            },
            "Crisis worsens": {
                "F1": 130, "F12": 65, "sigma1": 0.80, "sigma12": 0.45,
                "days": 30,
            },
            "Full escalation": {
                "F1": 150, "F12": 60, "sigma1": 0.90, "sigma12": 0.50,
                "days": 30,
            },
            "Ceasefire + 60 days": {
                "F1": 72, "F12": 70, "sigma1": 0.30, "sigma12": 0.28,
                "days": 60,
            },
        }

        print("\n--- Scenario Analysis (per barrel) ---")
        print(f"{'Scenario':30s} {'Spread':>8s} {'Put':>8s} {'Call':>8s} "
              f"{'P&L':>10s} {'P&L$':>12s}")
        print("-" * 85)

        results = {}
        for name, s in scenarios.items():
            T1_new = max(0, self.T1 - s["days"] / 365)
            T12_new = max(0, self.T12 - s["days"] / 365)

            r = self.reprice(s["F1"], s["F12"], T1_new, T12_new,
                             s["sigma1"], s["sigma12"])
            spread = r['spread']
            print(f"  {name:28s} ${spread:>6.0f}  "
                  f"${r['put_value']:>6.2f}  ${r['call_value']:>6.2f}  "
                  f"${r['pnl_per_bbl']:>+8.2f}  "
                  f"${r['pnl_total']:>+10,.0f}")
            results[name] = r

        return results

    def theta_decay_simulation(self, days=60):
        """Simulate P&L purely from time decay (no price/vol change)."""
        print(f"\n--- Theta Decay Simulation ({days} days, no price move) ---")
        print(f"{'Day':>5s} {'Put':>8s} {'Call':>8s} {'Total':>8s} {'P&L':>10s}")
        print("-" * 45)

        records = []
        for d in range(0, days + 1, 5):
            T1_new = max(0, self.T1 - d / 365)
            T12_new = max(0, self.T12 - d / 365)
            put_v = black76_price(self.F1, self.K1, T1_new, self.r,
                                  self.sigma1, 'put')
            call_v = black76_price(self.F12, self.K12, T12_new, self.r,
                                   self.sigma12, 'call')
            total = put_v + call_v
            pnl = total - self.total_cost
            records.append({'day': d, 'put': put_v, 'call': call_v,
                            'total': total, 'pnl': pnl})
            print(f"  {d:3d}   ${put_v:>6.2f}  ${call_v:>6.2f}  "
                  f"${total:>6.2f}  ${pnl:>+8.2f}")

        return pd.DataFrame(records)

    def spread_pnl_surface(self):
        """
        Compute P&L across a grid of M1 and M12 prices.
        Returns 2D array for heatmap plotting.
        """
        F1_range = np.arange(60, 160, 5)
        F12_range = np.arange(50, 100, 2.5)
        T1_new = max(0, self.T1 - 30 / 365)  # 30 days later
        T12_new = max(0, self.T12 - 30 / 365)

        pnl_grid = np.zeros((len(F12_range), len(F1_range)))

        for i, f12 in enumerate(F12_range):
            for j, f1 in enumerate(F1_range):
                # Adjust vol: higher when price is more extreme
                s1 = max(0.30, self.sigma1 * (f1 / self.F1) ** 0.3)
                s12 = max(0.25, self.sigma12 * (f12 / self.F12) ** 0.2)
                r = self.reprice(f1, f12, T1_new, T12_new, s1, s12)
                pnl_grid[i, j] = r['pnl_per_bbl']

        return F1_range, F12_range, pnl_grid

    def plot_all(self):
        """Generate comprehensive strategy visualization."""
        fig, axes = plt.subplots(2, 2, figsize=(18, 14))

        # --- Plot 1: P&L vs Spread at expiry ---
        ax = axes[0, 0]
        spreads = np.arange(-20, 80, 1)
        pnl_at_expiry = []
        for sp in spreads:
            # At M1 expiry, assume M12 call still has time value
            F1_exp = self.F12 + sp  # spread = F1 - F12
            put_intrinsic = max(self.K1 - F1_exp, 0)
            # M12 call still has ~12 months left
            call_val = black76_price(self.F12, self.K12, self.T12 - self.T1,
                                     self.r, self.sigma12, 'call')
            pnl = (put_intrinsic + call_val) - self.total_cost
            pnl_at_expiry.append(pnl)

        ax.plot(spreads, pnl_at_expiry, 'b-', linewidth=2)
        ax.axhline(0, color='black', linewidth=0.5)
        ax.axhline(-self.total_cost, color='red', linestyle='--',
                   label=f'Max loss: -${self.total_cost:.2f}')
        ax.axvline(self.initial_spread, color='orange', linestyle='--',
                   label=f'Current spread: ${self.initial_spread:.0f}')
        ax.set_xlabel('M1-M12 Spread ($/bbl)')
        ax.set_ylabel('P&L ($/bbl)')
        ax.set_title('P&L vs Spread at M1 Expiry')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # --- Plot 2: Theta decay ---
        ax = axes[0, 1]
        days = np.arange(0, 61)
        put_vals, call_vals = [], []
        for d in days:
            T1_new = max(0.001, self.T1 - d / 365)
            T12_new = max(0.001, self.T12 - d / 365)
            put_vals.append(black76_price(self.F1, self.K1, T1_new,
                                          self.r, self.sigma1, 'put'))
            call_vals.append(black76_price(self.F12, self.K12, T12_new,
                                           self.r, self.sigma12, 'call'))

        put_vals = np.array(put_vals)
        call_vals = np.array(call_vals)
        total_vals = put_vals + call_vals

        ax.plot(days, put_vals, 'r-', label='M1 Put', linewidth=1.5)
        ax.plot(days, call_vals, 'g-', label='M12 Call', linewidth=1.5)
        ax.plot(days, total_vals, 'b-', linewidth=2, label='Total')
        ax.axhline(self.total_cost, color='gray', linestyle=':', label='Initial cost')
        ax.set_xlabel('Days')
        ax.set_ylabel('Option Value ($/bbl)')
        ax.set_title('Theta Decay (no price or vol change)')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # --- Plot 3: P&L Heatmap ---
        ax = axes[1, 0]
        F1_range, F12_range, pnl_grid = self.spread_pnl_surface()

        im = ax.pcolormesh(F1_range, F12_range, pnl_grid,
                           cmap='RdYlGn', shading='auto',
                           vmin=-self.total_cost * 1.5,
                           vmax=self.total_cost * 3)
        ax.plot(self.F1, self.F12, 'k*', markersize=15, label='Current')
        ax.set_xlabel('M1 Price ($/bbl)')
        ax.set_ylabel('M12 Price ($/bbl)')
        ax.set_title('P&L Heatmap (30 days later)')
        plt.colorbar(im, ax=ax, label='P&L $/bbl')
        ax.legend()

        # Add spread contour lines
        for sp in [10, 20, 30, 40, 50]:
            ax.plot(F12_range + sp, F12_range, 'k--', alpha=0.2, linewidth=0.5)

        # --- Plot 4: Vega exposure ---
        ax = axes[1, 1]
        vol_range = np.arange(0.20, 1.01, 0.05)
        put_vega_pnl = []
        call_vega_pnl = []

        for v_shift in vol_range:
            ratio = v_shift / self.sigma1
            s1_new = v_shift
            s12_new = self.sigma12 * (ratio ** 0.5)  # far month moves less
            s12_new = max(0.20, min(0.80, s12_new))

            put_new = black76_price(self.F1, self.K1, self.T1, self.r,
                                    s1_new, 'put')
            call_new = black76_price(self.F12, self.K12, self.T12, self.r,
                                     s12_new, 'call')

            put_vega_pnl.append(put_new - self.put_price)
            call_vega_pnl.append(call_new - self.call_price)

        put_vega_pnl = np.array(put_vega_pnl)
        call_vega_pnl = np.array(call_vega_pnl)
        total_vega_pnl = put_vega_pnl + call_vega_pnl

        ax.plot(vol_range * 100, put_vega_pnl, 'r-', label='M1 Put', linewidth=1.5)
        ax.plot(vol_range * 100, call_vega_pnl, 'g-', label='M12 Call', linewidth=1.5)
        ax.plot(vol_range * 100, total_vega_pnl, 'b-', linewidth=2, label='Total')
        ax.axvline(self.sigma1 * 100, color='orange', linestyle='--',
                   label=f'Current IV: {self.sigma1:.0%}')
        ax.axhline(0, color='black', linewidth=0.5)
        ax.set_xlabel('Near-month Implied Volatility (%)')
        ax.set_ylabel('P&L from Vol Change ($/bbl)')
        ax.set_title('Vega Exposure: P&L vs Volatility')
        ax.legend()
        ax.grid(True, alpha=0.3)

        fig.suptitle('Calendar Spread Option: Buy M1 Put + Buy M12 Call\n'
                     f'Bet on Hormuz crisis spread (${self.initial_spread:.0f}) '
                     f'narrowing | Cost: ${self.total_cost:.2f}/bbl',
                     fontsize=14, fontweight='bold')
        plt.tight_layout()
        fig_path = os.path.join(REPORT_DIR, 'calendar_spread_option.png')
        fig.savefig(fig_path, dpi=150)
        plt.close()
        print(f"\nPlot saved: {fig_path}")


# =============================================================================
# Run
# =============================================================================

def run():
    # Current market (Hormuz crisis, April 2026)
    strat = CalendarSpreadOption(
        F1=112.25,      # WTI Jun-2026 (near month)
        K1=105.0,       # Put strike (slightly OTM)
        T1=2 / 12,      # 2 months to expiry
        sigma1=0.65,    # Near-month IV ~65% (crisis elevated)

        F12=69.75,      # WTI May-2027 (far month)
        K12=75.0,       # Call strike (slightly OTM)
        T12=14 / 12,    # 14 months to expiry
        sigma12=0.40,   # Far-month IV ~40%

        r=0.043,        # Risk-free rate
        notional_bbl=10000,  # 10,000 barrels
    )

    # 1. Summary
    strat.summary()

    # 2. Scenario analysis
    strat.scenario_analysis()

    # 3. Theta decay
    strat.theta_decay_simulation(days=60)

    # 4. Plots
    strat.plot_all()


if __name__ == "__main__":
    run()
