"""Trains an XGBoost model on engineered lag features with recursive forecasting."""

import os
from typing import Tuple

import joblib
import mlflow
import numpy as np
import pandas as pd
import xgboost as xgb

from src.features import engineer_features, get_feature_columns

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MODELS_DIR = os.path.join(_PROJECT_ROOT, "models")

FORECAST_HORIZON = 90
RANDOM_SEED = 42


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


def _build_next_row(history: pd.DataFrame, next_date: pd.Timestamp) -> pd.DataFrame:
    """Construct a single feature row for ``next_date`` from rolling history.

    Uses the last entry in ``history`` to compute lag and rolling features for
    the next prediction step in the recursive forecasting loop.

    Args:
        history:   DataFrame with all columns including sales and features,
                   covering at least 365 prior days.
        next_date: The date of the step we want to forecast.

    Returns:
        Single-row DataFrame with all feature columns populated.
    """
    sales = history["sales"].values
    n = len(sales)

    row: dict = {}
    row["date"] = next_date
    row["sales"] = np.nan

    # Time features
    row["day_of_week"] = next_date.dayofweek
    row["month"] = next_date.month
    row["quarter"] = next_date.quarter
    row["day_of_year"] = next_date.timetuple().tm_yday
    row["week_of_year"] = next_date.isocalendar()[1]
    row["is_weekend"] = int(next_date.dayofweek >= 5)
    row["is_month_start"] = int(next_date.day == 1)
    row["is_month_end"] = int(
        next_date.month != (next_date + pd.Timedelta(days=1)).month
    )

    # Lag features — index from end of history
    row["lag_7"]   = sales[n - 7]   if n >= 7   else np.nan
    row["lag_14"]  = sales[n - 14]  if n >= 14  else np.nan
    row["lag_28"]  = sales[n - 28]  if n >= 28  else np.nan
    row["lag_365"] = sales[n - 365] if n >= 365 else np.nan

    # Rolling statistics over history (no look-ahead)
    row["rolling_mean_7"]   = np.mean(sales[-7:])   if n >= 7   else np.nan
    row["rolling_mean_28"]  = np.mean(sales[-28:])  if n >= 28  else np.nan
    row["rolling_std_7"]    = np.std(sales[-7:])    if n >= 7   else np.nan
    row["rolling_mean_365"] = np.mean(sales[-365:]) if n >= 365 else np.nan

    return pd.DataFrame([row])


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def train_xgboost(
    df: pd.DataFrame,
    store: int = 1,
    item: int = 1,
) -> Tuple[xgb.XGBRegressor, np.ndarray, float, float]:
    """Train (or load cached) an XGBoost model and forecast 90 days via recursion.

    Feature engineering is applied via :func:`src.features.engineer_features`.
    The last 28 days of the training split are held out as a validation set for
    early stopping. Forecasting uses a recursive one-step-ahead strategy.

    Args:
        df:    Daily sales DataFrame with columns ``[date, sales, store, item]``.
        store: Store ID (used for model file naming).
        item:  Item ID (used for model file naming).

    Returns:
        Tuple of ``(model, forecast_array, mape, rmse)`` where
        ``forecast_array`` is a 1-D NumPy array of length 90.
    """
    print(f"\n{'='*56}")
    print(f"  START: XGBoost - Store {store}, Item {item}")
    print(f"{'='*56}")

    model_path = os.path.join(_MODELS_DIR, f"xgb_s{store}_i{item}.pkl")

    # ------------------------------------------------------------------
    # Feature engineering on full series
    # ------------------------------------------------------------------
    print("  Engineering features...")
    feat_df = engineer_features(df)
    feature_cols = get_feature_columns()

    # Train / test split (last 90 days = test, pre-feature-drop)
    # The test boundary is based on the original df, so we re-align
    cutoff_date = df["date"].iloc[-FORECAST_HORIZON]
    train_feat = feat_df[feat_df["date"] < cutoff_date].copy()
    test_feat  = feat_df[feat_df["date"] >= cutoff_date].copy()

    print(f"  Train size : {len(train_feat):,} rows "
          f"({train_feat['date'].min().date()} -> {train_feat['date'].max().date()})")
    print(f"  Test size  : {len(test_feat):,} rows "
          f"({test_feat['date'].min().date()} -> {test_feat['date'].max().date()})")

    actuals = test_feat["sales"].values

    X_train_full = train_feat[feature_cols].values
    y_train_full = train_feat["sales"].values

    # Validation split — last 28 days of training for early stopping
    val_size = 28
    X_tr = X_train_full[:-val_size]
    y_tr = y_train_full[:-val_size]
    X_val = X_train_full[-val_size:]
    y_val = y_train_full[-val_size:]

    # ------------------------------------------------------------------
    # Cache: skip retraining if model file already exists
    # ------------------------------------------------------------------
    if os.path.exists(model_path):
        print(f"  [cache] Loading existing model from {model_path}")
        model = joblib.load(model_path)
        # Recursive forecast from cache
        preds = _recursive_forecast(model, feat_df, feature_cols, cutoff_date)
        mape = _mape(actuals, preds)
        rmse = _rmse(actuals, preds)
        print(f"  MAPE : {mape:.4f}%  |  RMSE : {rmse:.4f}")
        print(f"  DONE: XGBoost (cached)\n")
        return model, preds, mape, rmse

    # ------------------------------------------------------------------
    # Train XGBoost
    # ------------------------------------------------------------------
    model = xgb.XGBRegressor(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        early_stopping_rounds=50,
        random_state=RANDOM_SEED,
        eval_metric="rmse",
        verbosity=0,
    )
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    print(f"  Best iteration: {model.best_iteration}")

    # ------------------------------------------------------------------
    # Feature importances
    # ------------------------------------------------------------------
    importances = model.feature_importances_
    imp_series = pd.Series(importances, index=feature_cols).sort_values(ascending=False)
    top3 = imp_series.head(3)
    print("  Top 3 features:")
    for feat, imp in top3.items():
        print(f"    {feat:<22} {imp:.4f}")

    # ------------------------------------------------------------------
    # Recursive forecast
    # ------------------------------------------------------------------
    preds = _recursive_forecast(model, feat_df, feature_cols, cutoff_date)
    preds = np.clip(preds, 0, None)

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
    top5_imp = {
        f"feat_imp_{k}": round(float(v), 6)
        for k, v in imp_series.head(5).items()
    }
    mlflow.set_experiment("demand-forecasting")
    with mlflow.start_run(run_name=f"xgboost_store{store}_item{item}"):
        mlflow.log_param("model", "xgboost")
        mlflow.log_param("store", store)
        mlflow.log_param("item", item)
        mlflow.log_param("n_estimators_max", 500)
        mlflow.log_param("n_estimators_best", model.best_iteration)
        mlflow.log_param("max_depth", 6)
        mlflow.log_param("learning_rate", 0.05)
        mlflow.log_param("subsample", 0.8)
        mlflow.log_param("colsample_bytree", 0.8)
        mlflow.log_param("train_size", len(X_tr))
        mlflow.log_param("forecast_horizon", FORECAST_HORIZON)
        mlflow.log_metrics(top5_imp)
        mlflow.log_metric("mape", round(mape, 4))
        mlflow.log_metric("rmse", round(rmse, 4))
        mlflow.log_artifact(model_path)

    print(f"{'='*56}")
    print(f"  DONE: XGBoost training complete\n")

    return model, preds, mape, rmse


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _recursive_forecast(
    model: xgb.XGBRegressor,
    feat_df: pd.DataFrame,
    feature_cols: list,
    cutoff_date: pd.Timestamp,
) -> np.ndarray:
    """Produce a 90-step recursive forecast starting from ``cutoff_date``.

    At each step, predict one day ahead, append the predicted value to the
    running history, and recompute features for the next step.

    Args:
        model:       Trained XGBoost model.
        feat_df:     Full feature DataFrame (train + test).
        feature_cols: List of feature column names.
        cutoff_date: First date of the forecast horizon.

    Returns:
        NumPy array of forecasted sales values, length ``FORECAST_HORIZON``.
    """
    # Seed history with training portion (including engineered features)
    history = feat_df[feat_df["date"] < cutoff_date].copy()
    # Keep only the columns we need for feature reconstruction
    history = history[["date", "sales"] + feature_cols].copy()

    predictions = []
    current_date = cutoff_date

    for _ in range(FORECAST_HORIZON):
        next_row = _build_next_row(history, current_date)
        X = next_row[feature_cols].values
        pred = float(model.predict(X)[0])
        pred = max(0.0, pred)

        # Append prediction to history (with features for next step)
        next_row["sales"] = pred
        history = pd.concat([history, next_row], ignore_index=True)
        predictions.append(pred)
        current_date += pd.Timedelta(days=1)

    return np.array(predictions)
