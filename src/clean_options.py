from __future__ import annotations

import os
import numpy as np
import pandas as pd
import requests


RAW_PATH = "data/raw/SPY_raw_options.csv"
PROCESSED_DIR = "data/processed"
PROCESSED_PATH = "data/processed/SPY_clean_options.csv"


# ----------------------------
# Spot Price (Nasdaq)
# ----------------------------
def clean_num(x):
    if x is None:
        return None
    x = str(x).replace("$", "").replace(",", "").strip()
    if x in {"", "--", "N/A", "nan"}:
        return None
    try:
        return float(x)
    except:
        return None


def get_spot_price(ticker: str = "SPY", asset_class: str = "etf") -> float:
    url = f"https://api.nasdaq.com/api/quote/{ticker}/info"

    headers = {
        "User-Agent": "Mozilla/5.0",
        "Accept": "application/json",
    }

    params = {"assetclass": asset_class}

    res = requests.get(url, headers=headers, params=params, timeout=30)
    res.raise_for_status()

    data = res.json()
    price = data["data"]["primaryData"]["lastSalePrice"]

    spot = clean_num(price)

    if spot is None:
        raise ValueError("Could not parse spot price")

    return spot


# ----------------------------
# Expiration Parser
# ----------------------------
def parse_expiration(exp_series: pd.Series) -> pd.Series:
    today = pd.Timestamp.today().normalize()
    current_year = today.year

    exp_series = exp_series.astype(str).str.strip()

    def fix_date(x):
        # If no year present → append current year
        if "," not in x:
            x = f"{x}, {current_year}"

        dt = pd.to_datetime(x, errors="coerce")

        # If still invalid → drop later
        if pd.isna(dt):
            return pd.NaT

        # If already passed → assume next year
        if dt < today:
            dt = dt + pd.DateOffset(years=1)

        return dt

    return exp_series.apply(fix_date)


# ----------------------------
# Main Cleaning Function
# ----------------------------
def clean_options(
    raw_path: str = RAW_PATH,
    output_path: str = PROCESSED_PATH,
    ticker: str = "SPY",
) -> pd.DataFrame:

    os.makedirs(PROCESSED_DIR, exist_ok=True)

    df = pd.read_csv(raw_path)

    # ----------------------------
    # Basic validation
    # ----------------------------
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

    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    # ----------------------------
    # Time fields
    # ----------------------------
    df["quote_datetime"] = pd.to_datetime(
        df["download_time_utc"], errors="coerce", utc=True
    )

    df["quote_datetime"] = df["quote_datetime"].dt.tz_localize(None)
    df["quote_date"] = df["quote_datetime"].dt.date

    df["expiration"] = parse_expiration(df["expiration"])

    df = df.dropna(subset=["quote_datetime", "expiration"])

    df["days_to_expiry"] = (df["expiration"] - df["quote_datetime"]).dt.days
    df["T"] = df["days_to_expiry"] / 365.0

    # ----------------------------
    # Numeric conversion
    # ----------------------------
    numeric_cols = ["strike", "bid", "ask", "lastPrice", "volume", "openInterest"]

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # ----------------------------
    # Prices
    # ----------------------------
    df["mid_price"] = (df["bid"] + df["ask"]) / 2
    df["spread"] = df["ask"] - df["bid"]
    df["relative_spread"] = df["spread"] / df["mid_price"]

    # ----------------------------
    # Spot + moneyness
    # ----------------------------
    spot = get_spot_price(ticker)
    df["spot"] = spot

    df["moneyness"] = df["strike"] / df["spot"]
    df["log_moneyness"] = np.log(df["moneyness"])

    # ----------------------------
    # Filtering (very important)
    # ----------------------------
    df = df[
        (df["strike"] > 0)
        & (df["bid"] > 0)
        & (df["ask"] > 0)
        & (df["ask"] >= df["bid"])
        & (df["mid_price"] > 0)
        & (df["T"] > 0)
        & (df["relative_spread"] < 0.5)
        & (df["moneyness"] > 0.7)
        & (df["moneyness"] < 1.3)
    ].copy()

    # ----------------------------
    # Final columns
    # ----------------------------
    cols = [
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

    df = df[cols].sort_values(["expiration", "option_type", "strike"])

    df.to_csv(output_path, index=False)

    print(f"Saved cleaned data → {output_path}")
    print(f"Rows: {len(df):,}")
    print(f"Spot: {spot:.2f}")

    return df


if __name__ == "__main__":
    clean_df = clean_options()
    print(clean_df.head())