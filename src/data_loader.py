from __future__ import annotations

import os
import re
from datetime import datetime, timezone

import pandas as pd
import requests


RAW_DATA_DIR = "data/raw"


def clean_num(x):
    if x is None:
        return None
    x = str(x).replace("$", "").replace(",", "").strip()
    if x in {"", "--", "N/A"}:
        return None
    return float(x)


def fetch_nasdaq_option_chain(ticker: str = "SPY") -> pd.DataFrame:
    os.makedirs(RAW_DATA_DIR, exist_ok=True)

    url = f"https://api.nasdaq.com/api/quote/{ticker}/option-chain"
    params = {
        "assetclass": "etf",
        "limit": 9999,
    }

    headers = {
        "User-Agent": "Mozilla/5.0",
        "Accept": "application/json",
        "Referer": f"https://www.nasdaq.com/market-activity/etf/{ticker}/option-chain",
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

        call = {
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

        put = {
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

        records.extend([call, put])

    df = pd.DataFrame(records)

    output_path = os.path.join(RAW_DATA_DIR, f"{ticker}_raw_options.csv")
    df.to_csv(output_path, index=False)

    print(f"Saved raw options data to: {output_path}")
    print(f"Rows: {len(df):,}")

    return df


if __name__ == "__main__":
    df = fetch_nasdaq_option_chain("SPY")
    print(df.head())