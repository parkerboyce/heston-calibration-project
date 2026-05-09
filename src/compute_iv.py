from __future__ import annotations

import os

import pandas as pd
from tqdm import tqdm

from bs_utils import implied_volatility

INPUT_PATH = "data/processed/SPY_clean_options.csv"
OUTPUT_PATH = "data/processed/SPY_options_with_iv.csv"

def compute_implied_vols(
        input_path: str = INPUT_PATH,
        output_path: str = OUTPUT_PATH,
        r: float = 0.045,
        q: float = 0.0,
) -> pd.DataFrame:
    df = pd.read_csv(input_path)
    df = df[
    (df["T"] >= 14/365)
    & (df["moneyness"] >= 0.85)
    & (df["moneyness"] <= 1.15)
    & (df["relative_spread"] < 0.2)
].copy()
    ivs = []

    for _, row in tqdm(df.iterrows(), total = len(df), desc="Computing implied vols"):
        iv = implied_volatility(
            market_price=row["mid_price"],
            S = row["spot"],
            K = row["strike"],
            T = row["T"],
            r = r,
            q=q,
            option_type=row["option_type"],
        )
        ivs.append(iv)

    df["bs_implied_vol"] = ivs
    df = df.dropna(subset=["bs_implied_vol"]).copy()

    df = df[
        (df["bs_implied_vol"] > 0.05)
        & (df["bs_implied_vol"] < 1.00)
    ].copy()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"Saved IV dataset to: {output_path}")
    print(f"Rows with valid IV: {len(df):,}")
    print(df[["option_type", "expiration", "strike", "mid_price", "bs_implied_vol"]].head())

    return df

if __name__ == "__main__":
    compute_implied_vols()

