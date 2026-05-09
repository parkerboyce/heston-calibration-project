from __future__ import annotations

import os

import numpy as np
import pandas as pd
from tqdm import tqdm

from bs_utils import implied_volatility
from heston_cf import HestonParams
from heston_pricer import heston_price


OUTPUT_PATH = "data/processed/heston_training_data.csv"


def sample_heston_parameters(rng: np.random.Generator) -> HestonParams:
    return HestonParams(
        kappa=rng.uniform(0.5, 5.0),
        theta=rng.uniform(0.01, 0.20),
        sigma=rng.uniform(0.10, 1.00),
        rho=rng.uniform(-0.95, -0.10),
        v0=rng.uniform(0.01, 0.20),
    )


def generate_one_sample(
    rng: np.random.Generator,
    S: float = 1.0,
    r: float = 0.045,
    q: float = 0.0,
) -> dict | None:
    params = sample_heston_parameters(rng)

    moneyness = rng.uniform(0.80, 1.20)
    K = S * moneyness

    T = rng.uniform(7 / 365, 1.0)

    option_type = "call"

    price = heston_price(
        S=S,
        K=K,
        T=T,
        r=r,
        q=q,
        params=params,
        option_type=option_type,
        integration_limit=50.0,
    )

    if not np.isfinite(price) or price <= 0:
        return None

    iv = implied_volatility(
        market_price=price,
        S=S,
        K=K,
        T=T,
        r=r,
        q=q,
        option_type=option_type,
    )

    if not np.isfinite(iv):
        return None

    if iv <= 0.01 or iv >= 2.0:
        return None

    return {
        "kappa": params.kappa,
        "theta": params.theta,
        "sigma": params.sigma,
        "rho": params.rho,
        "v0": params.v0,
        "moneyness": moneyness,
        "T": T,
        "r": r,
        "q": q,
        "option_type": option_type,
        "heston_price": price,
        "heston_iv": iv,
    }


def generate_training_data(
    n_samples: int = 5000,
    seed: int = 42,
    output_path: str = OUTPUT_PATH,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    rows = []

    attempts = 0
    max_attempts = n_samples * 5

    with tqdm(total=n_samples, desc="Generating Heston training data") as pbar:
        while len(rows) < n_samples and attempts < max_attempts:
            sample = generate_one_sample(rng)
            attempts += 1

            if sample is None:
                continue

            rows.append(sample)
            pbar.update(1)

    df = pd.DataFrame(rows)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"Saved training data to: {output_path}")
    print(f"Rows saved: {len(df):,}")
    print(f"Attempts: {attempts:,}")

    return df


if __name__ == "__main__":
    generate_training_data(n_samples=25000)