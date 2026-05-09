from __future__ import annotations

import os

import matplotlib.pyplot as plt
import plotly.graph_objects as go
import pandas as pd

INPUT_PATH = "data/processed/SPY_options_with_iv.csv"
OUTPUT_DIR = "reports/figures"

def load_iv_data(input_path: str = INPUT_PATH) -> pd.DataFrame:
    df = pd.read_csv(input_path)
    df["expiration"] = pd.to_datetime(df["expiration"])
    df = df.dropna(subset=["bs_implied_vol", "moneyness", "T"]).copy()

    df = df[
        (df["bs_implied_vol"] > 0.01)
        & (df["bs_implied_vol"] < 3.0)
        & (df["T"] > 0)
    ].copy()

    return df

def plot_single_smile(df: pd.DataFrame) -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    expiration = df["expiration"].sort_values().unique()[0]
    smile_df = df[df["expiration"] == expiration].copy()
    smile_df = smile_df.sort_values("moneyness")

    plt.figure(figsize=(10,6))
    plt.plot(smile_df["moneyness"], smile_df["bs_implied_vol"], marker="o", linestyle="-")
    plt.xlabel("Moneyness K/S")
    plt.ylabel("Black-Scholes Implied Volatility")
    plt.title(f"SPY Implied Volatility Smile - {pd.Timestamp(expiration).date()}")
    plt.grid(True)

    output_path = os.path.join(OUTPUT_DIR, "single_smile.png")
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Saved single smile plot to: {output_path}")

def plot_multiple_smiles(df: pd.DataFrame, max_expirations: int = 5) -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    expirations = df["expiration"].sort_values().unique()[:max_expirations]

    plt.figure(figsize=(10, 6))

    for expiration in expirations:
        subset = df[df["expiration"] == expiration].copy()
        subset = subset.sort_values("moneyness")

        plt.plot(
            subset["moneyness"],
            subset["bs_implied_vol"],
            marker="o",
            linestyle="-",
            label=str(pd.Timestamp(expiration).date()),
        )

    plt.xlabel("Moneyness K/S")
    plt.ylabel("Black-Scholes Implied Volatility")
    plt.title("SPY Implied Volatility Smiles Across Expirations")
    plt.legend()
    plt.grid(True)

    output_path = os.path.join(OUTPUT_DIR, "multiple_smiles.png")
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Saved multiple smiles plot to: {output_path}")

def plot_iv_surface(df: pd.DataFrame) ->None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    surface_df = df.copy()
    surface_df = surface_df.sort_values(["T", "moneyness"])

    fig = go.Figure(
        data = [
            go.Scatter3d(
                x = surface_df["moneyness"],
                y = surface_df["T"],
                z = surface_df["bs_implied_vol"],
                mode = "markers",
                marker = dict(
                    size=3,
                    color=surface_df["bs_implied_vol"],
                    colorscale="Viridis",
                    opacity=0.8,
                ),
            )
        ]
    )
    fig.update_layout(
        title="SPY Implied Volatility Surface",
        scene=dict(
            xaxis_title="Moneyness K/S",
            yaxis_title="Time to Maturity T",
            zaxis_title="Implied Volatility",
        )
    )
    output_path = os.path.join(OUTPUT_DIR, "iv_surface.html")
    fig.write_html(output_path)
    fig.show()

    print(f"Saved interactive IV surface to: {output_path}")

def main() -> None:
    df = load_iv_data()

    print(f"Loaded rows: {len(df):,}")
    print(f"Expirations: {df['expiration'].nunique()}")
    print(f"IV range: {df['bs_implied_vol'].min():.4f} to {df['bs_implied_vol'].max():.4f}")

    plot_single_smile(df)
    plot_multiple_smiles(df)
    plot_iv_surface(df)


if __name__ == "__main__":
    main()