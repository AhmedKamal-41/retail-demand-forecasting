"""Trains a Facebook Prophet model on a daily sales series and logs results to MLflow."""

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

def train_prophet(
    df: pd.DataFrame,
    store: int = 1,
    item: int = 1,
) -> Tuple[object, pd.DataFrame, float, float]:
    """Train (or load cached) a Prophet model and forecast 90 days ahead.

    Uses multiplicative seasonality with US public holidays and both yearly
    and weekly seasonality components. Evaluated against the last 90 days of
    the series. All parameters and metrics are logged to MLflow.

    Args:
        df:    Daily sales DataFrame with columns ``[date, sales, store, item]``.
        store: Store ID (used for model file naming).
        item:  Item ID (used for model file naming).

    Returns:
        Tuple of ``(model, forecast_df, mape, rmse)`` where ``forecast_df``
        is a Prophet forecast DataFrame covering the 90-day test horizon.
    """
    from prophet import Prophet  # deferred import — slow to load

    print(f"\n{'='*56}")
    print(f"  START: Prophet - Store {store}, Item {item}")
    print(f"{'='*56}")

    model_path = os.path.join(_MODELS_DIR, f"prophet_s{store}_i{item}.pkl")

    # ------------------------------------------------------------------
    # Train / test split  (last 90 days = test)
    # ------------------------------------------------------------------
    train_df = df.iloc[:-FORECAST_HORIZON].copy()
    test_df = df.iloc[-FORECAST_HORIZON:].copy()
    actuals = test_df["sales"].values

    print(f"  Train size : {len(train_df):,} rows "
          f"({train_df['date'].min().date()} -> {train_df['date'].max().date()})")
    print(f"  Test size  : {len(test_df):,} rows "
          f"({test_df['date'].min().date()} -> {test_df['date'].max().date()})")

    # ------------------------------------------------------------------
    # Cache: skip retraining if model file already exists
    # ------------------------------------------------------------------
    if os.path.exists(model_path):
        print(f"  [cache] Loading existing model from {model_path}")
        model = joblib.load(model_path)
        future = model.make_future_dataframe(periods=FORECAST_HORIZON)
        forecast = model.predict(future)
        preds = forecast.tail(FORECAST_HORIZON)["yhat"].values
        preds = np.clip(preds, 0, None)
        mape = _mape(actuals, preds)
        rmse = _rmse(actuals, preds)
        print(f"  MAPE : {mape:.4f}%  |  RMSE : {rmse:.4f}")
        print(f"  DONE: Prophet (cached)\n")
        return model, preds, mape, rmse

    # ------------------------------------------------------------------
    # Prepare Prophet-format data  (ds, y)
    # ------------------------------------------------------------------
    prophet_train = train_df.rename(columns={"date": "ds", "sales": "y"})[["ds", "y"]]

    # ------------------------------------------------------------------
    # Build and fit model
    # ------------------------------------------------------------------
    model = Prophet(
        seasonality_mode="multiplicative",
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        interval_width=0.95,
    )
    model.add_country_holidays(country_name="US")
    model.fit(prophet_train)

    # ------------------------------------------------------------------
    # Forecast
    # ------------------------------------------------------------------
    future = model.make_future_dataframe(periods=FORECAST_HORIZON)
    forecast = model.predict(future)
    preds = forecast.tail(FORECAST_HORIZON)["yhat"].values
    preds = np.clip(preds, 0, None)   # sales cannot be negative

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------
    mape = _mape(actuals, preds)
    rmse = _rmse(actuals, preds)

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
    with mlflow.start_run(run_name=f"prophet_store{store}_item{item}"):
        mlflow.log_param("model", "prophet")
        mlflow.log_param("store", store)
        mlflow.log_param("item", item)
        mlflow.log_param("seasonality_mode", "multiplicative")
        mlflow.log_param("yearly_seasonality", True)
        mlflow.log_param("weekly_seasonality", True)
        mlflow.log_param("country_holidays", "US")
        mlflow.log_param("train_size", len(train_df))
        mlflow.log_param("forecast_horizon", FORECAST_HORIZON)
        mlflow.log_metric("mape", round(mape, 4))
        mlflow.log_metric("rmse", round(rmse, 4))
        mlflow.log_artifact(model_path)

    print(f"{'='*56}")
    print(f"  DONE: Prophet training complete\n")

    return model, preds, mape, rmse
