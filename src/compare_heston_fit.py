from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

from bs_utils import implied_volatility
from heston_cf import HestonParams
from heston_pricer import heston_price


MARKET_IV_PATH = "data/processed/SPY_options_with_iv.csv"
CALIBRATION_PATH = "reports/heston_calibration_results.csv"
OUTPUT_DIR = "reports/figures"


def load_calibrated_params(path: str = CALIBRATION_PATH) -> HestonParams:
    results = pd.read_csv(path)
    row = results.iloc[0]

    return HestonParams(
        kappa=float(row["kappa"]),
        theta=float(row["theta"]),
        sigma=float(row["sigma"]),
        rho=float(row["rho"]),
        v0=float(row["v0"]),
    )


def load_market_data(path: str = MARKET_IV_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["expiration"] = pd.to_datetime(df["expiration"])

    df = df.dropna(
        subset=[
            "spot",
            "strike",
            "T",
            "option_type",
            "mid_price",
            "bs_implied_vol",
            "moneyness",
            "expiration",
        ]
    ).copy()

    df = df[
        (df["bs_implied_vol"] > 0.05)
        & (df["bs_implied_vol"] < 1.00)
        & (df["moneyness"] >= 0.85)
        & (df["moneyness"] <= 1.15)
        & (df["T"] > 0)
    ].copy()

    return df


def choose_expiration(df: pd.DataFrame) -> pd.Timestamp:
    counts = df.groupby("expiration").size().sort_values(ascending=False)
    return counts.index[0]


def compute_heston_iv_for_row(
    row: pd.Series,
    params: HestonParams,
    r: float = 0.045,
    q: float = 0.0,
) -> float:
    model_price = heston_price(
        S=float(row["spot"]),
        K=float(row["strike"]),
        T=float(row["T"]),
        r=r,
        params=params,
        option_type=str(row["option_type"]),
        q=q,
        integration_limit=50.0,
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


def add_heston_ivs(
    df: pd.DataFrame,
    params: HestonParams,
    r: float = 0.045,
    q: float = 0.0,
) -> pd.DataFrame:
    out = df.copy()

    model_ivs = []

    for _, row in tqdm(out.iterrows(), total=len(out), desc="Computing Heston IVs"):
        model_iv = compute_heston_iv_for_row(
            row=row,
            params=params,
            r=r,
            q=q,
        )
        model_ivs.append(model_iv)

    out["heston_implied_vol"] = model_ivs

    out = out.dropna(subset=["heston_implied_vol"]).copy()

    out = out[
        (out["heston_implied_vol"] > 0.05)
        & (out["heston_implied_vol"] < 1.00)
    ].copy()

    out["iv_error"] = out["heston_implied_vol"] - out["bs_implied_vol"]

    return out

def plot_market_vs_heston_smile(
    df: pd.DataFrame,
    expiration: pd.Timestamp,
) -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    subset = df[df["expiration"] == expiration].copy()
    subset = subset.sort_values("moneyness")

    plt.figure(figsize=(10, 6))

    plt.plot(
        subset["moneyness"],
        subset["bs_implied_vol"],
        marker="o",
        linestyle="-",
        label="Market IV",
    )

    plt.plot(
        subset["moneyness"],
        subset["heston_implied_vol"],
        marker="x",
        linestyle="--",
        label="Heston IV",
    )

    plt.xlabel("Moneyness K/S")
    plt.ylabel("Implied Volatility")
    plt.title(f"Market vs Heston IV Smile - {expiration.date()}")
    plt.legend()
    plt.grid(True)

    output_path = os.path.join(OUTPUT_DIR, "market_vs_heston_smile.png")
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Saved plot to: {output_path}")


def print_error_summary(df: pd.DataFrame) -> None:
    mse = np.mean(df["iv_error"] ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(df["iv_error"]))

    print("\nFit summary:")
    print(f"Rows compared: {len(df):,}")
    print(f"RMSE: {rmse:.6f}")
    print(f"MAE:  {mae:.6f}")
    print(f"Mean error: {df['iv_error'].mean():.6f}")


def main() -> None:
    params = load_calibrated_params()
    df = load_market_data()

    expiration = choose_expiration(df)
    print(f"Selected expiration for smile comparison: {expiration.date()}")

    compare_df = df[df["expiration"] == expiration].copy()

    compare_df = add_heston_ivs(compare_df, params=params)

    print_error_summary(compare_df)

    plot_market_vs_heston_smile(compare_df, expiration)


if __name__ == "__main__":
    main()
