"""Trains a two-layer PyTorch LSTM with a sliding-window sequence strategy."""

import os
from typing import Tuple

import joblib
import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MODELS_DIR = os.path.join(_PROJECT_ROOT, "models")

FORECAST_HORIZON = 90
WINDOW_SIZE = 28
HIDDEN_SIZE = 64
NUM_LAYERS = 2
DROPOUT = 0.2
EPOCHS = 20
BATCH_SIZE = 32
LEARNING_RATE = 0.001
RANDOM_SEED = 42


# ---------------------------------------------------------------------------
# Model definition
# ---------------------------------------------------------------------------

class LSTMForecaster(nn.Module):
    """Two-layer LSTM forecaster that predicts one step ahead.

    Architecture:
        LSTM (input_size=1, hidden_size=64, num_layers=2, dropout=0.2)
        -> Linear (64 -> 1)
    """

    def __init__(
        self,
        input_size: int = 1,
        hidden_size: int = HIDDEN_SIZE,
        num_layers: int = NUM_LAYERS,
        dropout: float = DROPOUT,
    ) -> None:
        """Initialise the LSTM forecaster.

        Args:
            input_size:  Number of input features per timestep (1 for univariate).
            hidden_size: Number of hidden units in each LSTM layer.
            num_layers:  Number of stacked LSTM layers.
            dropout:     Dropout probability between LSTM layers (0 disables it).
        """
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through LSTM + linear layer.

        Args:
            x: Input tensor of shape ``(batch, seq_len, input_size)``.

        Returns:
            Output tensor of shape ``(batch, 1)``.
        """
        # h0, c0 default to zeros
        lstm_out, _ = self.lstm(x)
        # Take only the last timestep's output
        last_out = lstm_out[:, -1, :]
        return self.fc(last_out)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mape(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Compute Mean Absolute Percentage Error, ignoring zero actuals."""
    mask = actual != 0
    return float(np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100)


def _rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Compute Root Mean Squared Error."""
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def _make_sequences(
    data: np.ndarray,
    window: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Slice a 1-D time series into (X, y) sequence pairs.

    Each sample ``X[i]`` is a window of length ``window`` and ``y[i]`` is the
    immediately following value.

    Args:
        data:   1-D array of scaled values.
        window: Sliding window length.

    Returns:
        Tuple ``(X, y)`` where ``X.shape = (n, window, 1)`` and
        ``y.shape = (n,)``.
    """
    X, y = [], []
    for i in range(len(data) - window):
        X.append(data[i: i + window])
        y.append(data[i + window])
    return np.array(X, dtype=np.float32).reshape(-1, window, 1), np.array(y, dtype=np.float32)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def train_lstm(
    df: pd.DataFrame,
    store: int = 1,
    item: int = 1,
) -> Tuple[LSTMForecaster, MinMaxScaler, np.ndarray, float, float]:
    """Train (or load cached) an LSTM model and forecast 90 days recursively.

    Sales are normalised with MinMaxScaler (fit on train only). Sequences of
    length 28 are fed into a 2-layer LSTM. The best checkpoint by validation
    loss is kept. Forecasting uses a recursive sliding-window strategy.

    Args:
        df:    Daily sales DataFrame with columns ``[date, sales, store, item]``.
        store: Store ID (used for model file naming).
        item:  Item ID (used for model file naming).

    Returns:
        Tuple of ``(model, scaler, forecast_array, mape, rmse)``.
    """
    # Reproducibility
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    print(f"\n{'='*56}")
    print(f"  START: LSTM - Store {store}, Item {item}")
    print(f"{'='*56}")

    model_path  = os.path.join(_MODELS_DIR, f"lstm_s{store}_i{item}.pt")
    scaler_path = os.path.join(_MODELS_DIR, f"lstm_scaler_s{store}_i{item}.pkl")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device : {device}")

    # ------------------------------------------------------------------
    # Train / test split  (last 90 days = test)
    # ------------------------------------------------------------------
    train_sales = df["sales"].values[:-FORECAST_HORIZON].reshape(-1, 1).astype(np.float32)
    test_sales  = df["sales"].values[-FORECAST_HORIZON:].astype(np.float32)

    print(f"  Train size : {len(train_sales):,}")
    print(f"  Test size  : {len(test_sales):,}")
    print(f"  Test range : {df['date'].iloc[-FORECAST_HORIZON].date()} -> "
          f"{df['date'].iloc[-1].date()}")

    # ------------------------------------------------------------------
    # Scaling  (fit on train only, never on test)
    # ------------------------------------------------------------------
    scaler = MinMaxScaler(feature_range=(0, 1))
    train_scaled = scaler.fit_transform(train_sales).flatten()

    # ------------------------------------------------------------------
    # Cache: skip retraining if model file already exists
    # ------------------------------------------------------------------
    if os.path.exists(model_path) and os.path.exists(scaler_path):
        print(f"  [cache] Loading existing model from {model_path}")
        scaler = joblib.load(scaler_path)
        model = LSTMForecaster().to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        preds = _recursive_forecast(model, scaler, train_sales, device)
        mape = _mape(test_sales, preds)
        rmse = _rmse(test_sales, preds)
        print(f"  MAPE : {mape:.4f}%  |  RMSE : {rmse:.4f}")
        print(f"  DONE: LSTM (cached)\n")
        return model, scaler, preds, mape, rmse

    # ------------------------------------------------------------------
    # Build sequences
    # ------------------------------------------------------------------
    X_all, y_all = _make_sequences(train_scaled, WINDOW_SIZE)

    # Val split — last 10% of sequences
    val_size = max(1, int(len(X_all) * 0.10))
    X_tr, X_val = X_all[:-val_size], X_all[-val_size:]
    y_tr, y_val = y_all[:-val_size], y_all[-val_size:]

    print(f"  Train sequences : {len(X_tr):,}")
    print(f"  Val   sequences : {len(X_val):,}")

    train_ds = TensorDataset(
        torch.tensor(X_tr, device=device),
        torch.tensor(y_tr, device=device),
    )
    val_ds = TensorDataset(
        torch.tensor(X_val, device=device),
        torch.tensor(y_val, device=device),
    )
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=False)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False)

    # ------------------------------------------------------------------
    # Model, optimiser, loss
    # ------------------------------------------------------------------
    model = LSTMForecaster(
        input_size=1,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
    ).to(device)

    optimiser = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    best_state = None

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    print(f"  Training for {EPOCHS} epochs...")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            optimiser.zero_grad()
            preds_batch = model(xb).squeeze(-1)
            loss = criterion(preds_batch, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimiser.step()
            train_loss += loss.item() * len(xb)
        train_loss /= len(train_ds)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                preds_batch = model(xb).squeeze(-1)
                val_loss += criterion(preds_batch, yb).item() * len(xb)
        val_loss /= len(val_ds)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if epoch % 10 == 0:
            print(f"    Epoch {epoch:>3}/{EPOCHS}  "
                  f"train_loss={train_loss:.6f}  val_loss={val_loss:.6f}")

    # Restore best checkpoint
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    print(f"  Best val loss  : {best_val_loss:.6f}")

    # ------------------------------------------------------------------
    # Recursive forecast on test horizon
    # ------------------------------------------------------------------
    preds = _recursive_forecast(model, scaler, train_sales, device)
    preds = np.clip(preds, 0, None)

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------
    mape = _mape(test_sales, preds)
    rmse = _rmse(test_sales, preds)

    print(f"  MAPE : {mape:.4f}%")
    print(f"  RMSE : {rmse:.4f}")

    # ------------------------------------------------------------------
    # Save model + scaler
    # ------------------------------------------------------------------
    os.makedirs(_MODELS_DIR, exist_ok=True)
    torch.save(model.state_dict(), model_path)
    joblib.dump(scaler, scaler_path)
    print(f"  Saved: {model_path}")
    print(f"  Saved: {scaler_path}")

    # ------------------------------------------------------------------
    # MLflow logging
    # ------------------------------------------------------------------
    mlflow.set_experiment("demand-forecasting")
    with mlflow.start_run(run_name=f"lstm_store{store}_item{item}"):
        mlflow.log_param("model", "lstm")
        mlflow.log_param("store", store)
        mlflow.log_param("item", item)
        mlflow.log_param("window_size", WINDOW_SIZE)
        mlflow.log_param("hidden_size", HIDDEN_SIZE)
        mlflow.log_param("num_layers", NUM_LAYERS)
        mlflow.log_param("dropout", DROPOUT)
        mlflow.log_param("epochs", EPOCHS)
        mlflow.log_param("batch_size", BATCH_SIZE)
        mlflow.log_param("learning_rate", LEARNING_RATE)
        mlflow.log_param("train_size", len(train_sales))
        mlflow.log_param("forecast_horizon", FORECAST_HORIZON)
        mlflow.log_metric("best_val_loss", round(best_val_loss, 6))
        mlflow.log_metric("mape", round(mape, 4))
        mlflow.log_metric("rmse", round(rmse, 4))
        mlflow.log_artifact(model_path)
        mlflow.log_artifact(scaler_path)

    print(f"{'='*56}")
    print(f"  DONE: LSTM training complete\n")

    return model, scaler, preds, mape, rmse


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _recursive_forecast(
    model: LSTMForecaster,
    scaler: MinMaxScaler,
    train_sales: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Produce a 90-step recursive forecast using the trained LSTM.

    Seeds the window with the last ``WINDOW_SIZE`` days of scaled training
    data, predicts one step, appends it to the window, and repeats.

    Args:
        model:       Trained LSTMForecaster in eval mode.
        scaler:      Fitted MinMaxScaler (used for inverse transform).
        train_sales: Raw (unscaled) training sales as a column vector.
        device:      Torch device to run inference on.

    Returns:
        1-D NumPy array of inverse-transformed predictions, length
        ``FORECAST_HORIZON``.
    """
    model.eval()
    train_scaled = scaler.transform(train_sales.reshape(-1, 1)).flatten()

    # Seed buffer with last WINDOW_SIZE scaled values
    window = list(train_scaled[-WINDOW_SIZE:])
    predictions_scaled = []

    with torch.no_grad():
        for _ in range(FORECAST_HORIZON):
            x = torch.tensor(
                np.array(window[-WINDOW_SIZE:], dtype=np.float32).reshape(1, WINDOW_SIZE, 1),
                device=device,
            )
            pred_scaled = model(x).item()
            pred_scaled = float(np.clip(pred_scaled, 0, 1))
            window.append(pred_scaled)
            predictions_scaled.append(pred_scaled)

    preds_inv = scaler.inverse_transform(
        np.array(predictions_scaled, dtype=np.float32).reshape(-1, 1)
    ).flatten()
    return preds_inv
