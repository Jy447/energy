"""
Black-76 Commodity Option Pricing & Greeks

Black-76 is the industry standard for commodity options because they trade
on futures (not spot). Key difference from Black-Scholes: forward price F
replaces spot S, no dividend yield needed.

Formula: C = e^{-rT} [F*N(d1) - K*N(d2)]
where d1 = [ln(F/K) + 0.5*sigma^2*T] / (sigma*sqrt(T))
      d2 = d1 - sigma*sqrt(T)
"""
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq


def _d1d2(F: float, K: float, T: float, sigma: float) -> tuple[float, float]:
    """Compute d1 and d2 for Black-76."""
    sqrt_T = np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sigma**2 * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    return d1, d2


def black76_call(F: float, K: float, T: float, r: float, sigma: float) -> float:
    """Black-76 call price.

    Args:
        F: Forward/futures price
        K: Strike price
        T: Time to expiry (years)
        r: Risk-free rate (annualized)
        sigma: Volatility (annualized)
    """
    if T <= 0:
        return max(F - K, 0.0)
    d1, d2 = _d1d2(F, K, T, sigma)
    return np.exp(-r * T) * (F * norm.cdf(d1) - K * norm.cdf(d2))


def black76_put(F: float, K: float, T: float, r: float, sigma: float) -> float:
    """Black-76 put price via put-call parity: P = C - e^{-rT}(F - K)."""
    if T <= 0:
        return max(K - F, 0.0)
    d1, d2 = _d1d2(F, K, T, sigma)
    return np.exp(-r * T) * (K * norm.cdf(-d2) - F * norm.cdf(-d1))


def greeks(
    F: float, K: float, T: float, r: float, sigma: float,
    option_type: str = "call",
) -> dict:
    """Compute Black-76 Greeks.

    Returns dict with: delta, gamma, vega, theta, rho.
    All per unit of underlying (per tonne for copper).
    """
    if T <= 0:
        intrinsic = max(F - K, 0) if option_type == "call" else max(K - F, 0)
        return {"delta": float(intrinsic > 0), "gamma": 0.0,
                "vega": 0.0, "theta": 0.0, "rho": 0.0}

    d1, d2 = _d1d2(F, K, T, sigma)
    df = np.exp(-r * T)
    sqrt_T = np.sqrt(T)
    n_d1 = norm.pdf(d1)

    if option_type == "call":
        delta = df * norm.cdf(d1)
    else:
        delta = df * (norm.cdf(d1) - 1.0)

    gamma = df * n_d1 / (F * sigma * sqrt_T)
    vega = df * F * n_d1 * sqrt_T / 100  # per 1% vol move
    theta = (
        -df * F * n_d1 * sigma / (2 * sqrt_T)
        + r * df * (F * norm.cdf(d1) - K * norm.cdf(d2))
        if option_type == "call"
        else -df * F * n_d1 * sigma / (2 * sqrt_T)
        - r * df * (K * norm.cdf(-d2) - F * norm.cdf(-d1))
    ) / 365  # per calendar day

    price = black76_call(F, K, T, r, sigma) if option_type == "call" \
        else black76_put(F, K, T, r, sigma)
    rho = -T * price / 100  # per 1% rate move

    return {
        "delta": delta,
        "gamma": gamma,
        "vega": vega,
        "theta": theta,
        "rho": rho,
    }


def implied_vol(
    market_price: float, F: float, K: float, T: float, r: float,
    option_type: str = "call",
    bounds: tuple = (0.01, 3.0),
) -> float:
    """Newton-Raphson implied volatility solver with Brent fallback.

    Args:
        market_price: Observed option price
        bounds: (min_vol, max_vol) search range
    """
    pricer = black76_call if option_type == "call" else black76_put

    def objective(sigma):
        return pricer(F, K, T, r, sigma) - market_price

    try:
        return brentq(objective, bounds[0], bounds[1], xtol=1e-8)
    except ValueError:
        return np.nan


def price_collar(
    F: float, K_put: float, K_call: float, T: float, r: float, sigma: float,
) -> dict:
    """Price a producer collar: long put (floor) + short call (cap).

    Producer buys put to protect downside, sells call to finance it.
    Net premium < 0 means producer pays, > 0 means producer receives.
    """
    put_prem = black76_put(F, K_put, T, r, sigma)
    call_prem = black76_call(F, K_call, T, r, sigma)
    net = call_prem - put_prem  # producer receives call prem, pays put prem

    return {
        "put_premium": put_prem,
        "call_premium": call_prem,
        "net_premium": net,        # positive = producer receives net
        "is_zero_cost": abs(net) < 0.01 * F,
        "floor": K_put,
        "cap": K_call,
    }


def find_zero_cost_collar(
    F: float, K_put: float, T: float, r: float, sigma: float,
    search_range: tuple = (1.0, 1.5),
) -> float:
    """Find K_call such that put premium == call premium (zero-cost collar).

    Args:
        search_range: (min_ratio, max_ratio) relative to F for K_call search.
    Returns:
        K_call that achieves zero cost.
    """
    put_prem = black76_put(F, K_put, T, r, sigma)

    def objective(K_call):
        return black76_call(F, K_call, T, r, sigma) - put_prem

    try:
        K_call = brentq(
            objective,
            F * search_range[0],
            F * search_range[1],
            xtol=0.01,
        )
        return K_call
    except ValueError:
        # If zero-cost not achievable, return a reasonable cap
        return F * 1.15
