from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class HestonParams:
    """Risk-neutral Heston model parameters.

    v0 and theta are variances, not volatilities. sigma is the volatility of
    variance, often called eta or xi in references.
    """

    kappa: float
    theta: float
    sigma: float
    rho: float
    v0: float


def as_heston_params(params: HestonParams | dict[str, float] | Iterable[float]) -> HestonParams:
    """Normalize dicts/tuples/lists into a HestonParams object."""
    if isinstance(params, HestonParams):
        return params

    if isinstance(params, dict):
        return HestonParams(
            kappa=float(params["kappa"]),
            theta=float(params["theta"]),
            sigma=float(params["sigma"]),
            rho=float(params["rho"]),
            v0=float(params["v0"]),
        )

    kappa, theta, sigma, rho, v0 = params
    return HestonParams(
        kappa=float(kappa),
        theta=float(theta),
        sigma=float(sigma),
        rho=float(rho),
        v0=float(v0),
    )


def validate_heston_params(params: HestonParams) -> None:
    """Raise ValueError for invalid Heston parameters."""
    if params.kappa <= 0:
        raise ValueError("kappa must be positive")
    if params.theta <= 0:
        raise ValueError("theta must be positive")
    if params.sigma < 0:
        raise ValueError("sigma must be non-negative")
    if params.v0 <= 0:
        raise ValueError("v0 must be positive")
    if not -1 < params.rho < 1:
        raise ValueError("rho must be strictly between -1 and 1")


def heston_cf(
    u: complex | np.ndarray,
    S: float,
    T: float,
    r: float,
    params: HestonParams | dict[str, float] | Iterable[float],
    q: float = 0.0,
) -> complex | np.ndarray:
    """Characteristic function of log(S_T) under the Heston model.

    Risk-neutral dynamics:
        dS_t = (r - q) S_t dt + sqrt(v_t) S_t dW_1
        dv_t = kappa(theta - v_t)dt + sigma sqrt(v_t)dW_2
        corr(dW_1, dW_2) = rho
    """
    p = as_heston_params(params)
    validate_heston_params(p)

    if S <= 0 or T <= 0:
        return np.nan

    u = np.asarray(u, dtype=np.complex128)
    i = 1j

    a = p.kappa * p.theta
    b = p.kappa
    d = np.sqrt((p.rho * p.sigma * i * u - b) ** 2 + p.sigma**2 * (u**2 + i * u))
    g = (b - p.rho * p.sigma * i * u - d) / (b - p.rho * p.sigma * i * u + d)

    exp_neg_dT = np.exp(-d * T)
    log_term = np.log((1 - g * exp_neg_dT) / (1 - g))

    C = (r - q) * i * u * T + (a / p.sigma**2) * (
        (b - p.rho * p.sigma * i * u - d) * T - 2 * log_term
    )
    D = ((b - p.rho * p.sigma * i * u - d) / p.sigma**2) * (
        (1 - exp_neg_dT) / (1 - g * exp_neg_dT)
    )

    value = np.exp(C + D * p.v0 + i * u * np.log(S))
    return value.item() if value.ndim == 0 else value


# Backwards-friendly alias for users who prefer a verbose name.
heston_characteristic_function = heston_cf
