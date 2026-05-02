from __future__ import annotations

import os
from datetime import datetime

import numpy as np
import pandas as pd


RAW_PATH = "data/raw/SPY_raw_options.csv"
PROCESSED_DIR = "data/processed"
PROCESSED_PATH = "data/processed/SPY_clean_options.csv"


def parse_expiration_dates(expiration_series: pd.Series) -> pd.Series:
    """
    Handles expiration formats like:
    - '2026-05-15'
    - 'May 1'
    - 'May 1, 2026'
    """

    current_year = pd.Timestamp.today().year
    today = pd.Timestamp.today().normalize()

    exp = expiration_series.astype(str).str.strip()

    # Add current year to values like "May 1"
    exp = exp.apply(
        lambda x: f"{x}, {current_year}"
        if len(x.split(",")) == 1 and not x[-4:].isdigit()
        else x
    )

    parsed = pd.to_datetime(exp, errors="coerce")

    # If parsed date is already in the past, assume next year
    parsed = parsed.where(parsed >= today, parsed + pd.DateOffset(years=1))

    return parsed


def clean_options(
    raw_path: str = RAW_PATH,
    processed_path: str = PROCESSED_PATH,
    spot: float = 500.0,
) -> pd.DataFrame:
    """
    Cleans raw option-chain data into a usable research dataset.

    Parameters
    ----------
    raw_path:
        Path to raw options CSV.
    processed_path:
        Output path for cleaned CSV.
    spot:
        Current underlying spot price. Temporary manual value.
        Later we will replace this with a robust market-data source.
    """

    os.makedirs(PROCESSED_DIR, exist_ok=True)

    df = pd.read_csv(raw_path)

    required_cols = [
        "ticker",
        "expiration",
        "option_type",
        "strike",
        "bid",
        "ask",
        "lastPrice",
        "volume",
        "openInterest",
        "download_time_utc",
    ]

    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in raw data: {missing}")

    df["quote_datetime"] = pd.to_datetime(
        df["download_time_utc"], errors="coerce", utc=True
    )

    df["quote_datetime_naive"] = df["quote_datetime"].dt.tz_localize(None)

    df["quote_date"] = df["quote_datetime"].dt.date

    df["expiration"] = parse_expiration_dates(df["expiration"])

    df = df.dropna(subset=["quote_datetime_naive", "expiration"])

    df["days_to_expiry"] = (
        df["expiration"] - df["quote_datetime_naive"]
    ).dt.days

    df["T"] = df["days_to_expiry"] / 365.0

    numeric_cols = [
        "strike",
        "bid",
        "ask",
        "lastPrice",
        "volume",
        "openInterest",
    ]

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["mid_price"] = (df["bid"] + df["ask"]) / 2.0
    df["spread"] = df["ask"] - df["bid"]
    df["relative_spread"] = df["spread"] / df["mid_price"]

    df["spot"] = float(spot)
    df["moneyness"] = df["strike"] / df["spot"]
    df["log_moneyness"] = np.log(df["moneyness"])

    # Basic quality filters
    df = df[
        (df["strike"] > 0)
        & (df["bid"] > 0)
        & (df["ask"] > 0)
        & (df["ask"] >= df["bid"])
        & (df["mid_price"] > 0)
        & (df["T"] > 0)
        & (df["relative_spread"] < 0.50)
        & (df["moneyness"] > 0.70)
        & (df["moneyness"] < 1.30)
    ].copy()

    useful_cols = [
        "ticker",
        "option_type",
        "quote_date",
        "expiration",
        "days_to_expiry",
        "T",
        "spot",
        "strike",
        "moneyness",
        "log_moneyness",
        "lastPrice",
        "bid",
        "ask",
        "mid_price",
        "spread",
        "relative_spread",
        "volume",
        "openInterest",
    ]

    df = df[useful_cols].sort_values(
        ["expiration", "option_type", "strike"]
    )

    df.to_csv(processed_path, index=False)

    print(f"Saved cleaned options data to: {processed_path}")
    print(f"Rows after cleaning: {len(df):,}")
    print(f"Manual spot price used: {spot:.2f}")

    return df


if __name__ == "__main__":
    clean_df = clean_options()
    print(clean_df.head())