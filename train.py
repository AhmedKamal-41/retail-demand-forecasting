"""DemandIQ — standalone training script.

Trains all 5 models (Prophet, ARIMA, XGBoost, LSTM, Ensemble) for a given
store-item pair, evaluates them, and writes deployment metadata to
``models/best_model_info.json``.

Usage:
    python train.py                  # store=1, item=1 (default)
    python train.py --store 2 --item 5
    python train.py --store 3 --item 10 --all
"""

import argparse
import sys
import os

# Allow running from project root without installing the package
_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


def _train_one(store: int, item: int) -> None:
    """Run the full pipeline for a single store-item pair."""
    from src.load_data import load_and_prepare
    from src.train_prophet import train_prophet
    from src.train_arima import train_arima
    from src.train_xgboost import train_xgboost
    from src.train_lstm import train_lstm
    from src.ensemble import build_ensemble
    from src.evaluate import evaluate_all
    from src.export_models import export_for_deployment

    print(f"\n{'#'*60}")
    print(f"#  DemandIQ Training - Store {store}, Item {item}")
    print(f"{'#'*60}\n")

    # ------------------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------------------
    df = load_and_prepare(store=store, item=item)
    actuals = df["sales"].values[-90:]

    # ------------------------------------------------------------------
    # 2. Train individual models
    # ------------------------------------------------------------------
    _, fc_prophet, mape_prophet, rmse_prophet   = train_prophet(df, store, item)
    _, fc_arima,   mape_arima,   rmse_arima     = train_arima(df, store, item)
    _, fc_xgb,     mape_xgb,     rmse_xgb       = train_xgboost(df, store, item)
    _, _, fc_lstm, mape_lstm,    rmse_lstm       = train_lstm(df, store, item)

    # ------------------------------------------------------------------
    # 3. Ensemble
    # ------------------------------------------------------------------
    forecasts = {
        "prophet": fc_prophet,
        "arima":   fc_arima,
        "xgboost": fc_xgb,
        "lstm":    fc_lstm,
    }
    mapes = {
        "prophet": mape_prophet,
        "arima":   mape_arima,
        "xgboost": mape_xgb,
        "lstm":    mape_lstm,
    }
    fc_ens, mape_ens, rmse_ens = build_ensemble(forecasts, mapes, actuals, store, item)

    # ------------------------------------------------------------------
    # 4. Evaluate all models
    # ------------------------------------------------------------------
    results = {
        "prophet":  (fc_prophet, mape_prophet, rmse_prophet),
        "arima":    (fc_arima,   mape_arima,   rmse_arima),
        "xgboost":  (fc_xgb,     mape_xgb,     rmse_xgb),
        "lstm":     (fc_lstm,    mape_lstm,    rmse_lstm),
        "ensemble": (fc_ens,     mape_ens,     rmse_ens),
    }
    winner, _, dollar_savings = evaluate_all(results, actuals)

    # ------------------------------------------------------------------
    # 5. Export best model metadata
    # ------------------------------------------------------------------
    import numpy as np
    naive_mape = float(
        np.mean(np.abs((actuals[actuals != 0] - actuals[0]) / actuals[actuals != 0])) * 100
    )
    export_for_deployment(
        winner_name=winner,
        mape=results[winner][1],
        rmse=results[winner][2],
        dollar_savings=dollar_savings,
        store=store,
        item=item,
        baseline_mape=naive_mape,
    )

    print(f"\n{'#'*60}")
    print(f"#  Training complete - winner: {winner.upper()}")
    print(f"#  Launch app:  streamlit run app.py")
    print(f"{'#'*60}\n")


def _train_all() -> None:
    """Train every store-item combination in the dataset."""
    from src.load_data import get_all_series
    pairs = get_all_series()
    total = len(pairs)
    for idx, (store, item) in enumerate(pairs, 1):
        print(f"\n[{idx}/{total}] Store {store}, Item {item}")
        try:
            _train_one(store, item)
        except Exception as exc:
            print(f"  [!] Failed: {exc}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DemandIQ model training")
    parser.add_argument("--store", type=int, default=1,
                        help="Store ID to train (default: 1)")
    parser.add_argument("--item",  type=int, default=1,
                        help="Item ID to train (default: 1)")
    parser.add_argument("--all",   action="store_true",
                        help="Train all 500 store-item combinations")
    args = parser.parse_args()

    if args.all:
        _train_all()
    else:
        _train_one(store=args.store, item=args.item)
