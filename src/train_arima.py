"""Trains a SARIMA model via pmdarima auto_arima and logs results to MLflow."""

import os
from typing import Tuple

import joblib
import mlflow
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MODELS_DIR = os.path.join(_PROJECT_ROOT, "models")

FORECAST_HORIZON = 90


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


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def train_arima(
    df: pd.DataFrame,
    store: int = 1,
    item: int = 1,
) -> Tuple[object, np.ndarray, float, float]:
    """Train (or load cached) an auto-ARIMA model and forecast 90 days ahead.

    Uses ``pmdarima.auto_arima`` with stepwise search and weekly seasonality
    (``m=7``). Evaluated against the last 90 days of the series. All parameters
    and metrics are logged to MLflow.

    Args:
        df:    Daily sales DataFrame with columns ``[date, sales, store, item]``.
        store: Store ID (used for model file naming).
        item:  Item ID (used for model file naming).

    Returns:
        Tuple of ``(model, forecast_array, mape, rmse)`` where
        ``forecast_array`` is a 1-D NumPy array of length 90.
    """
    import pmdarima as pm  # deferred import

    print(f"\n{'='*56}")
    print(f"  START: ARIMA - Store {store}, Item {item}")
    print(f"{'='*56}")

    model_path = os.path.join(_MODELS_DIR, f"arima_s{store}_i{item}.pkl")

    # ------------------------------------------------------------------
    # Train / test split  (last 90 days = test)
    # ------------------------------------------------------------------
    train_series = df["sales"].values[:-FORECAST_HORIZON]
    test_series = df["sales"].values[-FORECAST_HORIZON:]

    print(f"  Train size : {len(train_series):,}")
    print(f"  Test size  : {len(test_series):,}")
    print(f"  Test range : {df['date'].iloc[-FORECAST_HORIZON].date()} -> "
          f"{df['date'].iloc[-1].date()}")

    # ------------------------------------------------------------------
    # Cache: skip retraining if model file already exists
    # ------------------------------------------------------------------
    if os.path.exists(model_path):
        print(f"  [cache] Loading existing model from {model_path}")
        model = joblib.load(model_path)
        preds = model.predict(n_periods=FORECAST_HORIZON)
        preds = np.clip(preds, 0, None)
        mape = _mape(test_series, preds)
        rmse = _rmse(test_series, preds)
        order = model.order
        seasonal_order = model.seasonal_order
        print(f"  Order      : {order}  Seasonal: {seasonal_order}")
        print(f"  MAPE : {mape:.4f}%  |  RMSE : {rmse:.4f}")
        print(f"  DONE: ARIMA (cached)\n")
        return model, preds, mape, rmse

    # ------------------------------------------------------------------
    # Auto-ARIMA search
    # ------------------------------------------------------------------
    print("  Running auto_arima search (stepwise, m=7)...")
    model = pm.auto_arima(
        train_series,
        start_p=1, start_q=1,
        max_p=3,   max_q=3,
        d=None,                 # auto-determine differencing
        seasonal=True,
        m=7,                    # weekly seasonality
        start_P=0, start_Q=0,
        max_P=2,   max_Q=2,
        D=1,
        stepwise=True,
        information_criterion="aic",
        error_action="ignore",
        suppress_warnings=True,
        random_state=42,
    )

    order = model.order
    seasonal_order = model.seasonal_order
    print(f"  Best order : ARIMA{order} x {seasonal_order}")

    # ------------------------------------------------------------------
    # Forecast
    # ------------------------------------------------------------------
    preds = model.predict(n_periods=FORECAST_HORIZON)
    preds = np.clip(preds, 0, None)

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------
    mape = _mape(test_series, preds)
    rmse = _rmse(test_series, preds)

    print(f"  MAPE : {mape:.4f}%")
    print(f"  RMSE : {rmse:.4f}")

    # ------------------------------------------------------------------
    # Save model
    # ------------------------------------------------------------------
    os.makedirs(_MODELS_DIR, exist_ok=True)
    joblib.dump(model, model_path)
    print(f"  Saved: {model_path}")

    # ------------------------------------------------------------------
    # MLflow logging
    # ------------------------------------------------------------------
    mlflow.set_experiment("demand-forecasting")
    with mlflow.start_run(run_name=f"arima_store{store}_item{item}"):
        mlflow.log_param("model", "arima")
        mlflow.log_param("store", store)
        mlflow.log_param("item", item)
        mlflow.log_param("p", order[0])
        mlflow.log_param("d", order[1])
        mlflow.log_param("q", order[2])
        mlflow.log_param("P", seasonal_order[0])
        mlflow.log_param("D", seasonal_order[1])
        mlflow.log_param("Q", seasonal_order[2])
        mlflow.log_param("m", seasonal_order[3])
        mlflow.log_param("train_size", len(train_series))
        mlflow.log_param("forecast_horizon", FORECAST_HORIZON)
        mlflow.log_metric("mape", round(mape, 4))
        mlflow.log_metric("rmse", round(rmse, 4))
        mlflow.log_artifact(model_path)

    print(f"{'='*56}")
    print(f"  DONE: ARIMA training complete\n")

    return model, preds, mape, rmse
