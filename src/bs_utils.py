from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

def black_scholes_price(
        S: float,
        K: float,
        T: float,
        r: float,
        sigma: float,
        option_type:str="call",
        q: float = 0.0, 
) -> float:
    """Assumes continuous dividend 'q', prices Euro calls and puts"""
    if S <= 0 or K <= 0 or T <= 0 or sigma <= 0:
        return np.nan
    
    d1 = (np.log(S/K) + (r - q + (sigma**2 / 2)*T)) / (sigma * np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)

    if option_type.lower() == "call":
        return S * np.exp(-q*T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    
    if option_type.lower() == "put":
        return K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q*T) * norm.cdf(-d1)
    
    raise ValueError("option_type must be 'call' or 'put'")

def implied_volatility(
        market_price:float,
        S: float,
        K: float,
        T: float,
        r: float,
        option_type: str = "call",
        q: float = 0.0,
        sigma_lower: float = 1e-6,
        sigma_upper: float = 5.0,
) -> float:
    """Solve for IV using Brent's method"""
    if market_price <= 0 or S <= 0 or K <= 0 or T <= 0:
        return np.nan
    
    def objective(sigma: float) -> float:
        return black_scholes_price(S, K, T, r, sigma, option_type, q) - market_price
    
    try:
        return brentq(objective, sigma_lower, sigma_upper, maxiter=1000)
    except ValueError:
        return np.nan