from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from typing import Iterable
from tqdm import tqdm

from bs_utils import implied_volatility
from heston_cf import HestonParams
from heston_pricer import heston_price

INPUT_PATH = "data/processed/SPY_options_with_iv.csv"
OUTPUT_PATH = "reports/heston_calibration_results.csv"

def load_market_data(
        input_path: str = INPUT_PATH,
    max_rows: int = 200,
    random_state: int = 42,) -> pd.DataFrame:
    """
    Load market implied-volatility data for Heston calibration.

    We use a small sample first because Heston calibration is slow.
    """

    df = pd.read_csv(input_path)

    required_cols = [
        "spot",
        "strike",
        "T",
        "option_type",
        "mid_price",
        "bs_implied_vol",
        "moneyness",
        "expiration",
    ]

    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df.dropna(subset=required_cols).copy()

    df = df[
        (df["T"] > 0)
        & (df["spot"] > 0)
        & (df["strike"] > 0)
        & (df["mid_price"] > 0)
        & (df["bs_implied_vol"] > 0.05)
        & (df["bs_implied_vol"] < 1.00)
        & (df["moneyness"] >= 0.85)
        & (df["moneyness"] <= 1.15)
    ].copy()

    if max_rows is not None and len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=random_state).copy()

    df = df.reset_index(drop=True)

    print(f"Loaded calibration rows: {len(df):,}")

    return df

def params_from_array(x: Iterable[float]) -> HestonParams:
    """
    Convert optimizer parameter vector into HestonParams.

    x = [kappa, theta, sigma, rho, v0]
    """

    kappa, theta, sigma, rho, v0 = x

    return HestonParams(
        kappa=float(kappa),
        theta=float(theta),
        sigma=float(sigma),
        rho=float(rho),
        v0=float(v0),
    )

def model_iv_for_row(
    row: pd.Series,
    params: HestonParams,
    r: float = 0.045,
    q: float = 0.0,
) -> float:
    """
    Compute Heston model implied volatility for one option row.

    Heston params -> Heston price -> Black-Scholes implied volatility
    """
    model_price = heston_price(
        S=float(row["spot"]),
        K=float(row["strike"]),
        T=float(row["T"]),
        r=r,
        params=params,
        option_type=str(row["option_type"]),
        q=q,
    )
    if not np.isfinite(model_price) or model_price <= 0:
        return np.nan
    
    model_iv = implied_volatility(
        market_price=model_price,
        S=float(row["spot"]),
        K=float(row["strike"]),
        T=float(row["T"]),
        r=r,
        option_type=str(row["option_type"]),
        q=q,
    )
    return model_iv

def calibration_objective(
    x: Iterable[float],
    market_df: pd.DataFrame,
    r: float = 0.045,
    q: float = 0.0,
    penalty: float = 1e3,
) -> float:
    """
    Objective function for Heston calibration.

    Returns mean squared error between market IV and model IV.
    """
    try:
        params = params_from_array(x)
    except Exception:
        return penalty
    
    errors = []

    for _, row in market_df.iterrows():
        model_iv = model_iv_for_row(row=row, params=params, r=r, q=q)
        market_iv = float(row["bs_implied_vol"])

        if not np.isfinite(model_iv):
            errors.append(1.0)
            continue

        errors.append(model_iv - market_iv)

    if len(errors) == 0:
        return penalty
    
    mse = float(np.mean(np.square(errors)))

    if not np.isfinite(mse):
        return penalty

    return mse

def calibrate_heston(
    market_df: pd.DataFrame,
    r: float = 0.045,
    q: float = 0.0,
) -> tuple[HestonParams, float, object]:
    """
    Run numerical calibration of Heston parameters.
    """

    initial_guess = np.array([
        2.0,    # kappa
        0.04,   # theta
        0.30,   # sigma / vol of vol
        -0.70,  # rho
        0.04,   # v0
    ])

    bounds = [
        (0.1, 10.0),    # kappa
        (0.001, 1.0),   # theta
        (0.01, 3.0),    # sigma
        (-0.99, 0.99),  # rho
        (0.001, 1.0),   # v0
    ]

    print("Starting Heston calibration...")

    result = minimize(
        fun=calibration_objective,
        x0=initial_guess,
        args=(market_df, r, q),
        method="L-BFGS-B",
        bounds=bounds,
        options={
            "maxiter": 25,
            "disp": True,
        },
    )

    best_params = params_from_array(result.x)
    final_loss = float(result.fun)

    return best_params, final_loss, result

def save_calibration_results(
    params: HestonParams,
    final_loss: float,
    output_path: str = OUTPUT_PATH,
) -> None:
    """
    Save calibrated Heston parameters.
    """

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    results_df = pd.DataFrame(
        [
            {
                "kappa": params.kappa,
                "theta": params.theta,
                "sigma": params.sigma,
                "rho": params.rho,
                "v0": params.v0,
                "final_mse": final_loss,
                "final_rmse": np.sqrt(final_loss),
            }
        ]
    )

    results_df.to_csv(output_path, index=False)

    print(f"Saved calibration results to: {output_path}")


def main() -> None:
    market_df = load_market_data(max_rows=50)

    best_params, final_loss, result = calibrate_heston(market_df)

    print("\nCalibration complete.")
    print(f"Success: {result.success}")
    print(f"Message: {result.message}")

    print("\nBest Heston parameters:")
    print(f"kappa: {best_params.kappa:.6f}")
    print(f"theta: {best_params.theta:.6f}")
    print(f"sigma: {best_params.sigma:.6f}")
    print(f"rho:   {best_params.rho:.6f}")
    print(f"v0:    {best_params.v0:.6f}")

    print(f"\nFinal MSE:  {final_loss:.8f}")
    print(f"Final RMSE: {np.sqrt(final_loss):.8f}")

    save_calibration_results(best_params, final_loss)


if __name__ == "__main__":
    main()