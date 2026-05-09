from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from scipy.integrate import quad

from bs_utils import black_scholes_price
from heston_cf import HestonParams, as_heston_params, heston_cf, validate_heston_params


def _valid_market_inputs(S: float, K: float, T: float) -> bool:
    return np.isfinite(S) and np.isfinite(K) and np.isfinite(T) and S > 0 and K > 0 and T > 0


def _deterministic_variance_vol(params: HestonParams, T: float) -> float:
    """Average-vol fallback when vol-of-vol is zero."""
    if params.kappa <= 1e-12:
        avg_var = params.v0
    else:
        avg_var = params.theta + (params.v0 - params.theta) * (1 - np.exp(-params.kappa * T)) / (
            params.kappa * T
        )
    return float(np.sqrt(max(avg_var, 0.0)))


def _risk_neutral_probability(
    probability_number: int,
    S: float,
    K: float,
    T: float,
    r: float,
    params: HestonParams,
    q: float,
    integration_limit: float,
    epsabs: float,
    epsrel: float,
) -> float:
    if probability_number not in {1, 2}:
        raise ValueError("probability_number must be 1 or 2")

    log_K = np.log(K)
    phi_minus_i = heston_cf(-1j, S, T, r, params, q)

    def integrand(u: float) -> float:
        u_complex = complex(u, 0.0)
        if probability_number == 1:
            numerator = heston_cf(u_complex - 1j, S, T, r, params, q)
            denominator = 1j * u_complex * phi_minus_i
        else:
            numerator = heston_cf(u_complex, S, T, r, params, q)
            denominator = 1j * u_complex

        return float(np.real(np.exp(-1j * u_complex * log_K) * numerator / denominator))

    integral, _ = quad(
        integrand,
        1e-8,
        integration_limit,
        epsabs=epsabs,
        epsrel=epsrel,
        limit=250,
    )
    return float(0.5 + integral / np.pi)


def heston_call_price(
    S: float,
    K: float,
    T: float,
    r: float,
    params: HestonParams | dict[str, float] | Iterable[float],
    q: float = 0.0,
    integration_limit: float = 100.0,
    epsabs: float = 1e-8,
    epsrel: float = 1e-6,
) -> float:
    """Price a European call option with the semi-closed Heston formula."""
    if not _valid_market_inputs(S, K, T):
        return np.nan

    p = as_heston_params(params)
    validate_heston_params(p)

    if p.sigma <= 1e-10:
        vol = _deterministic_variance_vol(p, T)
        return float(black_scholes_price(S, K, T, r, vol, option_type="call", q=q))

    P1 = _risk_neutral_probability(1, S, K, T, r, p, q, integration_limit, epsabs, epsrel)
    P2 = _risk_neutral_probability(2, S, K, T, r, p, q, integration_limit, epsabs, epsrel)

    price = S * np.exp(-q * T) * P1 - K * np.exp(-r * T) * P2
    lower_bound = max(0.0, S * np.exp(-q * T) - K * np.exp(-r * T))
    upper_bound = S * np.exp(-q * T)
    return float(np.clip(price, lower_bound, upper_bound))


def heston_price(
    S: float,
    K: float,
    T: float,
    r: float,
    params: HestonParams | dict[str, float] | Iterable[float],
    option_type: str = "call",
    q: float = 0.0,
    integration_limit: float = 100.0,
    epsabs: float = 1e-8,
    epsrel: float = 1e-6,
) -> float:
    """Price a European call or put under Heston.

    Put prices are obtained through put-call parity using the call price.
    """
    option_type = option_type.lower()
    if option_type not in {"call", "put"}:
        raise ValueError("option_type must be 'call' or 'put'")

    call = heston_call_price(S, K, T, r, params, q, integration_limit, epsabs, epsrel)
    if option_type == "call" or np.isnan(call):
        return call

    put = call - S * np.exp(-q * T) + K * np.exp(-r * T)
    return float(max(put, 0.0))


def heston_prices(
    S: float | np.ndarray,
    K: float | np.ndarray,
    T: float | np.ndarray,
    r: float,
    params: HestonParams | dict[str, float] | Iterable[float],
    option_type: str | Iterable[str] = "call",
    q: float = 0.0,
    integration_limit: float = 100.0,
    epsabs: float = 1e-8,
    epsrel: float = 1e-6,
) -> np.ndarray:
    """Vectorized convenience wrapper around heston_price."""
    S_arr, K_arr, T_arr = np.broadcast_arrays(S, K, T)

    if isinstance(option_type, str):
        option_types = np.full(S_arr.shape, option_type, dtype=object)
    else:
        option_types = np.asarray(list(option_type), dtype=object)
        option_types = np.broadcast_to(option_types, S_arr.shape)

    prices = np.empty(S_arr.shape, dtype=float)
    for idx in np.ndindex(S_arr.shape):
        prices[idx] = heston_price(
            float(S_arr[idx]),
            float(K_arr[idx]),
            float(T_arr[idx]),
            r,
            params,
            str(option_types[idx]),
            q,
            integration_limit,
            epsabs,
            epsrel,
        )

    return prices


def add_heston_prices(
    df: pd.DataFrame,
    params: HestonParams | dict[str, float] | Iterable[float],
    r: float = 0.045,
    q: float = 0.0,
    price_col: str = "heston_price",
    spot_col: str = "spot",
    strike_col: str = "strike",
    maturity_col: str = "T",
    option_type_col: str = "option_type",
    integration_limit: float = 100.0,
) -> pd.DataFrame:
    """Return a copy of an options DataFrame with Heston model prices added."""
    required = {spot_col, strike_col, maturity_col, option_type_col}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    out = df.copy()
    out[price_col] = [
        heston_price(
            S=row[spot_col],
            K=row[strike_col],
            T=row[maturity_col],
            r=r,
            params=params,
            option_type=row[option_type_col],
            q=q,
            integration_limit=integration_limit,
        )
        for _, row in out.iterrows()
    ]
    return out

if __name__ == "__main__":
    params = {
        "kappa": 2.0,
        "theta": 0.04,
        "sigma": 0.30,
        "rho": -0.70,
        "v0": 0.04,
    }

    S = 720.65
    K = 720.0
    T = 30 / 365
    r = 0.045
    q = 0.0

    call_price = heston_price(
        S=S,
        K=K,
        T=T,
        r=r,
        params=params,
        option_type="call",
        q=q,
    )

    put_price = heston_price(
        S=S,
        K=K,
        T=T,
        r=r,
        params=params,
        option_type="put",
        q=q,
    )

    print(f"Heston call price: {call_price:.4f}")
    print(f"Heston put price:  {put_price:.4f}")