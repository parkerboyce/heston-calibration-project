from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any

import pandas as pd
import requests


RAW_DATA_DIR = "data/raw"


def ensure_dirs() -> None:
    """Create required project folders."""
    os.makedirs(RAW_DATA_DIR, exist_ok=True)


def clean_num(value: Any) -> float | None:
    """
    Convert Nasdaq numeric strings into floats.

    Examples:
    "$5.20" -> 5.20
    "1,250" -> 1250.0
    "--" -> None
    """

    if value is None:
        return None

    value = str(value).replace("$", "").replace(",", "").strip()

    if value in {"", "--", "N/A", "nan"}:
        return None

    try:
        return float(value)
    except ValueError:
        return None


def get_spot_price(ticker: str = "SPY", asset_class: str = "etf") -> float:
    """
    Pull the latest spot price from Nasdaq's quote info endpoint.
    """

    url = f"https://api.nasdaq.com/api/quote/{ticker}/info"

    params = {
        "assetclass": asset_class,
    }

    headers = {
        "User-Agent": "Mozilla/5.0",
        "Accept": "application/json",
        "Referer": f"https://www.nasdaq.com/market-activity/{asset_class}/{ticker}",
    }

    response = requests.get(url, params=params, headers=headers, timeout=30)
    response.raise_for_status()

    data = response.json()

    price_text = data["data"]["primaryData"]["lastSalePrice"]

    spot = clean_num(price_text)

    if spot is None:
        raise ValueError(f"Could not parse spot price for {ticker}: {price_text}")

    return spot


def fetch_nasdaq_option_chain(
    ticker: str = "SPY",
    asset_class: str = "etf",
) -> pd.DataFrame:
    """
    Download current option-chain snapshot from Nasdaq.

    Saves:
        data/raw/{ticker}_raw_options.csv
    """

    ensure_dirs()

    url = f"https://api.nasdaq.com/api/quote/{ticker}/option-chain"

    params = {
        "assetclass": asset_class,
        "limit": 9999,
    }

    headers = {
        "User-Agent": "Mozilla/5.0",
        "Accept": "application/json",
        "Referer": f"https://www.nasdaq.com/market-activity/{asset_class}/{ticker}/option-chain",
    }

    response = requests.get(url, params=params, headers=headers, timeout=30)
    response.raise_for_status()

    data = response.json()

    rows = data["data"]["table"]["rows"]

    records = []
    download_time = datetime.now(timezone.utc).isoformat()

    for row in rows:
        strike = clean_num(row.get("strike"))
        expiration = row.get("expiryDate") or row.get("expirationDate")

        if strike is None or expiration is None:
            continue

        call_record = {
            "ticker": ticker,
            "expiration": expiration,
            "option_type": "call",
            "strike": strike,
            "lastPrice": clean_num(row.get("c_Last")),
            "bid": clean_num(row.get("c_Bid")),
            "ask": clean_num(row.get("c_Ask")),
            "volume": clean_num(row.get("c_Volume")),
            "openInterest": clean_num(row.get("c_Openinterest")),
            "download_time_utc": download_time,
        }

        put_record = {
            "ticker": ticker,
            "expiration": expiration,
            "option_type": "put",
            "strike": strike,
            "lastPrice": clean_num(row.get("p_Last")),
            "bid": clean_num(row.get("p_Bid")),
            "ask": clean_num(row.get("p_Ask")),
            "volume": clean_num(row.get("p_Volume")),
            "openInterest": clean_num(row.get("p_Openinterest")),
            "download_time_utc": download_time,
        }

        records.extend([call_record, put_record])

    df = pd.DataFrame(records)

    if df.empty:
        raise RuntimeError(f"No option-chain rows downloaded for {ticker}")

    output_path = os.path.join(RAW_DATA_DIR, f"{ticker}_raw_options.csv")
    df.to_csv(output_path, index=False)

    print(f"Saved raw options data to: {output_path}")
    print(f"Rows downloaded: {len(df):,}")

    return df


if __name__ == "__main__":
    ticker = "SPY"
    asset_class = "etf"

    spot = get_spot_price(ticker=ticker, asset_class=asset_class)
    print(f"{ticker} spot price from Nasdaq: {spot:.2f}")

    options_df = fetch_nasdaq_option_chain(
        ticker=ticker,
        asset_class=asset_class,
    )

    print(options_df.head())