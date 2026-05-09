from __future__ import annotations

import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


DATA_PATH = "data/processed/heston_training_data.csv"
MODEL_DIR = "reports/models"
FIGURE_DIR = "reports/figures"


FEATURE_COLS = [
    "kappa",
    "theta",
    "sigma",
    "rho",
    "v0",
    "moneyness",
    "T",
]

TARGET_COL = "heston_iv"


class HestonSurrogateNN(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def load_training_data(path: str = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)

    df = df.dropna(subset=FEATURE_COLS + [TARGET_COL]).copy()

    df = df[
        (df[TARGET_COL] > 0.01)
        & (df[TARGET_COL] < 2.0)
    ].copy()

    return df


def prepare_data(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    X = df[FEATURE_COLS].values.astype(np.float32)
    y = df[TARGET_COL].values.astype(np.float32).reshape(-1, 1)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=seed,
    )

    x_scaler = StandardScaler()
    y_scaler = StandardScaler()

    X_train_scaled = x_scaler.fit_transform(X_train)
    X_test_scaled = x_scaler.transform(X_test)

    y_train_scaled = y_scaler.fit_transform(y_train)
    y_test_scaled = y_scaler.transform(y_test)

    train_dataset = TensorDataset(
        torch.tensor(X_train_scaled, dtype=torch.float32),
        torch.tensor(y_train_scaled, dtype=torch.float32),
    )

    test_dataset = TensorDataset(
        torch.tensor(X_test_scaled, dtype=torch.float32),
        torch.tensor(y_test_scaled, dtype=torch.float32),
    )

    return train_dataset, test_dataset, X_test_scaled, y_test, x_scaler, y_scaler


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    epochs: int = 100,
    lr: float = 1e-3,
) -> tuple[list[float], list[float]]:
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    train_losses = []
    test_losses = []

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0

        for xb, yb in train_loader:
            optimizer.zero_grad()

            preds = model(xb)
            loss = loss_fn(preds, yb)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(xb)

        train_loss /= len(train_loader.dataset)

        model.eval()
        test_loss = 0.0

        with torch.no_grad():
            for xb, yb in test_loader:
                preds = model(xb)
                loss = loss_fn(preds, yb)
                test_loss += loss.item() * len(xb)

        test_loss /= len(test_loader.dataset)

        train_losses.append(train_loss)
        test_losses.append(test_loss)

        if (epoch + 1) % 10 == 0:
            print(
                f"Epoch {epoch + 1:03d} | "
                f"Train Loss: {train_loss:.6f} | "
                f"Test Loss: {test_loss:.6f}"
            )

    return train_losses, test_losses


def evaluate_model(
    model: nn.Module,
    X_test_scaled: np.ndarray,
    y_test: np.ndarray,
    y_scaler: StandardScaler,
) -> tuple[np.ndarray, dict]:
    model.eval()

    with torch.no_grad():
        preds_scaled = model(torch.tensor(X_test_scaled, dtype=torch.float32)).numpy()

    preds = y_scaler.inverse_transform(preds_scaled)

    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
    mae = float(mean_absolute_error(y_test, preds))

    metrics = {
        "rmse": rmse,
        "mae": mae,
    }

    print("\nSurrogate model performance:")
    print(f"RMSE: {rmse:.6f}")
    print(f"MAE:  {mae:.6f}")

    return preds, metrics


def plot_training_loss(train_losses: list[float], test_losses: list[float]) -> None:
    os.makedirs(FIGURE_DIR, exist_ok=True)

    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(test_losses, label="Test Loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("Heston Surrogate Training Loss")
    plt.legend()
    plt.grid(True)

    output_path = os.path.join(FIGURE_DIR, "surrogate_training_loss.png")
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Saved training loss plot to: {output_path}")


def plot_predictions(y_test: np.ndarray, preds: np.ndarray) -> None:
    os.makedirs(FIGURE_DIR, exist_ok=True)

    plt.figure(figsize=(8, 8))
    plt.scatter(y_test, preds, alpha=0.5)
    plt.xlabel("True Heston IV")
    plt.ylabel("Predicted Heston IV")
    plt.title("NN Surrogate: Predicted vs True Heston IV")
    plt.grid(True)

    min_val = min(float(y_test.min()), float(preds.min()))
    max_val = max(float(y_test.max()), float(preds.max()))
    plt.plot([min_val, max_val], [min_val, max_val], linestyle="--")

    output_path = os.path.join(FIGURE_DIR, "surrogate_predicted_vs_true.png")
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.show()

    print(f"Saved prediction plot to: {output_path}")


def save_model(
    model: nn.Module,
    x_scaler: StandardScaler,
    y_scaler: StandardScaler,
    metrics: dict,
) -> None:
    os.makedirs(MODEL_DIR, exist_ok=True)

    model_path = os.path.join(MODEL_DIR, "heston_surrogate.pt")
    metadata_path = os.path.join(MODEL_DIR, "heston_surrogate_metadata.pt")

    torch.save(model.state_dict(), model_path)

    torch.save(
        {
            "feature_cols": FEATURE_COLS,
            "target_col": TARGET_COL,
            "x_scaler": x_scaler,
            "y_scaler": y_scaler,
            "metrics": metrics,
        },
        metadata_path,
    )

    print(f"Saved model to: {model_path}")
    print(f"Saved metadata to: {metadata_path}")


def benchmark_prediction_speed(
    model: nn.Module,
    X_test_scaled: np.ndarray,
    n_repeats: int = 100,
) -> None:
    model.eval()

    x_tensor = torch.tensor(X_test_scaled, dtype=torch.float32)

    start = time.perf_counter()

    with torch.no_grad():
        for _ in range(n_repeats):
            _ = model(x_tensor)

    end = time.perf_counter()

    total_predictions = len(X_test_scaled) * n_repeats
    elapsed = end - start

    print("\nNN prediction speed:")
    print(f"Total predictions: {total_predictions:,}")
    print(f"Elapsed time: {elapsed:.6f} seconds")
    print(f"Predictions/sec: {total_predictions / elapsed:,.0f}")


def main() -> None:
    df = load_training_data()
    print(f"Loaded rows: {len(df):,}")

    train_dataset, test_dataset, X_test_scaled, y_test, x_scaler, y_scaler = prepare_data(df)

    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)

    model = HestonSurrogateNN(input_dim=len(FEATURE_COLS))

    train_losses, test_losses = train_model(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        epochs=100,
        lr=1e-3,
    )

    preds, metrics = evaluate_model(
        model=model,
        X_test_scaled=X_test_scaled,
        y_test=y_test,
        y_scaler=y_scaler,
    )

    plot_training_loss(train_losses, test_losses)
    plot_predictions(y_test, preds)

    benchmark_prediction_speed(model, X_test_scaled)

    save_model(model, x_scaler, y_scaler, metrics)


if __name__ == "__main__":
    main()