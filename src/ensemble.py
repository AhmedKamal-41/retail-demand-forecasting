"""Combines individual model forecasts into a weighted or simple-average ensemble."""

import os
from typing import Dict, Tuple

import mlflow
import numpy as np

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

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

def build_ensemble(
    forecasts: Dict[str, np.ndarray],
    mapes: Dict[str, float],
    actuals: np.ndarray,
    store: int = 1,
    item: int = 1,
) -> Tuple[np.ndarray, float, float]:
    """Combine individual model forecasts and return the better ensemble strategy.

    Evaluates two combination strategies:

    1. **Simple average** — equal weight for all models.
    2. **Weighted average** — each model is weighted by ``1 / MAPE`` so that
       more accurate models contribute more to the final forecast.

    The strategy with the lower MAPE on the test actuals is returned.

    Args:
        forecasts: Mapping of ``{model_name: forecast_array}`` where each
            array has length ``FORECAST_HORIZON``.
        mapes:     Mapping of ``{model_name: mape}`` from individual training.
        actuals:   True sales values for the 90-day test horizon.
        store:     Store ID (for MLflow run naming).
        item:      Item ID (for MLflow run naming).

    Returns:
        Tuple of ``(ensemble_forecast, mape, rmse)`` for the winning strategy.
    """
    print(f"\n{'='*56}")
    print(f"  START: Ensemble - Store {store}, Item {item}")
    print(f"{'='*56}")

    if len(forecasts) == 0:
        raise ValueError("forecasts dict is empty - need at least one model")

    arrays = np.stack(list(forecasts.values()), axis=0)   # (n_models, horizon)
    names  = list(forecasts.keys())

    # ------------------------------------------------------------------
    # Strategy 1: Simple average
    # ------------------------------------------------------------------
    simple_avg = np.mean(arrays, axis=0)
    simple_avg = np.clip(simple_avg, 0, None)
    mape_simple = _mape(actuals, simple_avg)
    rmse_simple = _rmse(actuals, simple_avg)

    # ------------------------------------------------------------------
    # Strategy 2: Weighted average  (weight = 1 / MAPE)
    # ------------------------------------------------------------------
    raw_weights = np.array([1.0 / max(mapes[n], 1e-6) for n in names])
    norm_weights = raw_weights / raw_weights.sum()
    weighted_avg = np.average(arrays, axis=0, weights=norm_weights)
    weighted_avg = np.clip(weighted_avg, 0, None)
    mape_weighted = _mape(actuals, weighted_avg)
    rmse_weighted = _rmse(actuals, weighted_avg)

    # ------------------------------------------------------------------
    # Pick winner
    # ------------------------------------------------------------------
    if mape_weighted <= mape_simple:
        winner_name = "weighted_average"
        winner_forecast = weighted_avg
        winner_mape = mape_weighted
        winner_rmse = rmse_weighted
        weights_used = {n: round(float(w), 4) for n, w in zip(names, norm_weights)}
    else:
        winner_name = "simple_average"
        winner_forecast = simple_avg
        winner_mape = mape_simple
        winner_rmse = rmse_simple
        weights_used = {n: round(1.0 / len(names), 4) for n in names}

    print(f"  Simple avg   -> MAPE={mape_simple:.4f}%  RMSE={rmse_simple:.4f}")
    print(f"  Weighted avg -> MAPE={mape_weighted:.4f}%  RMSE={rmse_weighted:.4f}")
    print(f"  Winner       : {winner_name}")
    print()
    print("  Individual model MAPE comparison:")
    for name in names:
        delta = mapes[name] - winner_mape
        direction = "^" if delta > 0 else "v"
        print(f"    {name:<12} MAPE={mapes[name]:.4f}%  "
              f"(ensemble {direction} {abs(delta):.2f}pp)")
    print(f"  Ensemble MAPE : {winner_mape:.4f}%")
    print(f"  Ensemble RMSE : {winner_rmse:.4f}")

    # ------------------------------------------------------------------
    # MLflow logging
    # ------------------------------------------------------------------
    mlflow.set_experiment("demand-forecasting")
    with mlflow.start_run(run_name=f"ensemble_store{store}_item{item}"):
        mlflow.log_param("model", "ensemble")
        mlflow.log_param("store", store)
        mlflow.log_param("item", item)
        mlflow.log_param("strategy", winner_name)
        mlflow.log_param("n_models", len(names))
        mlflow.log_param("component_models", ",".join(names))
        mlflow.log_param("forecast_horizon", FORECAST_HORIZON)
        for n, w in weights_used.items():
            mlflow.log_param(f"weight_{n}", w)
        for n in names:
            mlflow.log_metric(f"mape_{n}", round(mapes[n], 4))
        mlflow.log_metric("mape_simple_avg", round(mape_simple, 4))
        mlflow.log_metric("mape_weighted_avg", round(mape_weighted, 4))
        mlflow.log_metric("mape", round(winner_mape, 4))
        mlflow.log_metric("rmse", round(winner_rmse, 4))

    print(f"{'='*56}")
    print(f"  DONE: Ensemble complete\n")

    return winner_forecast, winner_mape, winner_rmse
