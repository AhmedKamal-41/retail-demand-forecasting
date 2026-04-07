"""DemandIQ — train all models for every store-item combination.

Usage
-----
    python train_all.py                              # train all 500 pairs (crash-stops on error)
    python train_all.py --store 1 --item 1           # single pair
    python train_all.py --sequential                 # fault-tolerant: skip failures, log errors
    python train_all.py --sequential --start-store 2 --start-item 5   # resume from pair

Skip logic: if ALL model artefacts AND the per-pair JSON already exist the
pair is skipped, so the script is safe to interrupt and resume.

Failed pairs (--sequential mode) are written to models/failed_pairs.log.
"""

import argparse
import json
import os
import sys
import time
import traceback
from datetime import date

# Fix Windows cp1252 encoding for progress output
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import mlflow
import numpy as np

_MODELS_DIR   = os.path.join(_ROOT, "models")
_FAILED_LOG   = os.path.join(_MODELS_DIR, "failed_pairs.log")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _pair_json_path(store: int, item: int) -> str:
    return os.path.join(_MODELS_DIR, f"best_model_store{store}_item{item}.json")


def _all_artefacts_exist(store: int, item: int) -> bool:
    """Return True only when every model file AND the JSON are present."""
    paths = [
        os.path.join(_MODELS_DIR, f"prophet_s{store}_i{item}.pkl"),
        os.path.join(_MODELS_DIR, f"arima_s{store}_i{item}.pkl"),
        os.path.join(_MODELS_DIR, f"xgb_s{store}_i{item}.pkl"),
        os.path.join(_MODELS_DIR, f"lstm_s{store}_i{item}.pt"),
        os.path.join(_MODELS_DIR, f"lstm_scaler_s{store}_i{item}.pkl"),
        _pair_json_path(store, item),
    ]
    return all(os.path.exists(p) for p in paths)


def _naive_mape(actuals: np.ndarray) -> float:
    naive = np.full(len(actuals), actuals[0])
    mask  = actuals != 0
    return float(np.mean(np.abs((actuals[mask] - naive[mask]) / actuals[mask])) * 100)


def _log_failure(store: int, item: int, error: str) -> None:
    """Append a failure record to models/failed_pairs.log."""
    os.makedirs(_MODELS_DIR, exist_ok=True)
    with open(_FAILED_LOG, "a", encoding="utf-8") as fh:
        fh.write(
            f"store={store} item={item} date={date.today()} "
            f"error={error.strip()}\n"
        )


def _resume_pairs(pairs: list, start_store: int, start_item: int) -> list:
    """Return the slice of pairs starting at (start_store, start_item).

    If the exact pair is not in the list, starts at the first pair where
    (store, item) >= (start_store, start_item) in sort order.
    """
    for i, (s, it) in enumerate(pairs):
        if (s, it) >= (start_store, start_item):
            return pairs[i:]
    return []


# ---------------------------------------------------------------------------
# Single pair training
# ---------------------------------------------------------------------------

def _train_pair(store: int, item: int) -> dict:
    """Train all 4 models + ensemble for one store-item pair.

    Returns the metadata dict that was written to JSON.
    """
    from src.load_data      import load_and_prepare
    from src.train_prophet  import train_prophet
    from src.train_arima    import train_arima
    from src.train_xgboost  import train_xgboost
    from src.train_lstm     import train_lstm
    from src.ensemble       import build_ensemble
    from src.evaluate       import evaluate_all

    df      = load_and_prepare(store=store, item=item)
    actuals = df["sales"].values[-90:]
    baseline_mape = _naive_mape(actuals)

    # --- individual models -------------------------------------------------
    _, fc_prophet, mape_prophet, rmse_prophet = train_prophet(df, store, item)
    _, fc_arima,   mape_arima,   rmse_arima   = train_arima(df, store, item)
    _, fc_xgb,     mape_xgb,     rmse_xgb     = train_xgboost(df, store, item)
    _, _, fc_lstm, mape_lstm,    rmse_lstm     = train_lstm(df, store, item)

    # --- ensemble ----------------------------------------------------------
    forecasts = {
        "prophet": fc_prophet, "arima": fc_arima,
        "xgboost": fc_xgb,     "lstm":  fc_lstm,
    }
    mapes_dict = {
        "prophet": mape_prophet, "arima": mape_arima,
        "xgboost": mape_xgb,     "lstm":  mape_lstm,
    }
    fc_ens, mape_ens, rmse_ens = build_ensemble(
        forecasts, mapes_dict, actuals, store, item
    )

    # --- evaluate ----------------------------------------------------------
    results = {
        "prophet":  (fc_prophet, mape_prophet, rmse_prophet),
        "arima":    (fc_arima,   mape_arima,   rmse_arima),
        "xgboost":  (fc_xgb,     mape_xgb,     rmse_xgb),
        "lstm":     (fc_lstm,    mape_lstm,    rmse_lstm),
        "ensemble": (fc_ens,     mape_ens,     rmse_ens),
    }
    winner_name, _, dollar_savings = evaluate_all(results, actuals)

    # --- build + save JSON -------------------------------------------------
    all_results_json = {
        name: {"mape": round(float(mape), 4), "rmse": round(float(rmse), 4)}
        for name, (_, mape, rmse) in results.items()
    }
    meta = {
        "store":          store,
        "item":           item,
        "best_model":     winner_name,
        "mape":           round(float(results[winner_name][1]), 4),
        "rmse":           round(float(results[winner_name][2]), 4),
        "baseline_mape":  round(float(baseline_mape), 4),
        "dollar_savings": round(float(dollar_savings), 2),
        "all_results":    all_results_json,
        "trained_on":     str(date.today()),
    }

    os.makedirs(_MODELS_DIR, exist_ok=True)
    with open(_pair_json_path(store, item), "w") as f:
        json.dump(meta, f, indent=2)

    return meta


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def _run(pairs: list, sequential: bool = False) -> None:
    total     = len(pairs)
    completed = 0
    failed    = 0
    skipped   = 0
    all_best_mapes: list[float] = []
    t_start = time.time()

    os.makedirs(_MODELS_DIR, exist_ok=True)

    # Create the parent run and immediately close it so the individual model
    # training scripts (which call mlflow.start_run without nested=True) don't
    # clash with an already-active run.  We re-open it by run_id at the end to
    # log aggregate metrics.
    mlflow.set_experiment("demand-forecasting-full-run")
    parent_run = mlflow.start_run(run_name="full_portfolio_training")
    parent_run_id = parent_run.info.run_id
    mlflow.log_param("total_pairs", total)
    mlflow.log_param("sequential",  sequential)
    mlflow.end_run()

    width = len(str(total))

    for idx, (store, item) in enumerate(pairs, 1):
        prefix = f"[{idx:>{width}}/{total}] Store {store:>2}, Item {item:>2}"

        # ── skip if fully cached ──────────────────────────────────────────
        if _all_artefacts_exist(store, item):
            try:
                with open(_pair_json_path(store, item)) as f:
                    cached = json.load(f)
                all_best_mapes.append(float(cached["mape"]))
            except Exception:
                pass
            print(f"{prefix} — skipped (cached)")
            skipped += 1
            continue

        # ── train ────────────────────────────────────────────────────────
        if sequential:
            try:
                meta = _train_pair(store, item)
                winner = meta["best_model"].upper()
                mape   = meta["mape"]
                all_best_mapes.append(mape)
                completed += 1
                print(
                    f"{prefix} — "
                    f"Prophet [ok]  ARIMA [ok]  XGBoost [ok]  LSTM [ok]"
                    f"  -> {winner}  MAPE={mape:.2f}%"
                )
            except Exception as exc:
                err_summary = str(exc).splitlines()[0]          # first line only
                err_full    = traceback.format_exc()
                _log_failure(store, item, err_full)
                failed += 1
                print(f"{prefix} — FAILED: {err_summary}  (logged to failed_pairs.log)")
        else:
            # Let exceptions propagate so the caller sees the full traceback.
            meta = _train_pair(store, item)
            winner = meta["best_model"].upper()
            mape   = meta["mape"]
            all_best_mapes.append(mape)
            completed += 1
            print(
                f"{prefix} — "
                f"Prophet [ok]  ARIMA [ok]  XGBoost [ok]  LSTM [ok]"
                f"  -> {winner}  MAPE={mape:.2f}%"
            )

    # ── log aggregate metrics back to the parent run ──────────────────────
    if all_best_mapes:
        mlflow.set_experiment("demand-forecasting-full-run")
        with mlflow.start_run(run_id=parent_run_id):
            mlflow.log_metric("pairs_completed", completed)
            mlflow.log_metric("pairs_failed",    failed)
            mlflow.log_metric("pairs_skipped",   skipped)
            mlflow.log_metric("avg_best_mape",   round(float(np.mean(all_best_mapes)), 4))
            mlflow.log_metric("min_best_mape",   round(float(np.min(all_best_mapes)),  4))
            mlflow.log_metric("max_best_mape",   round(float(np.max(all_best_mapes)),  4))

    elapsed  = (time.time() - t_start) / 60
    avg_mape = float(np.mean(all_best_mapes)) if all_best_mapes else 0.0

    print(f"\n{'='*56}")
    print(f"  Completed                    : {completed}")
    print(f"  Failed                       : {failed}")
    print(f"  Skipped (already trained)    : {skipped}")
    print(f"  Avg best MAPE across pairs   : {avg_mape:.2f}%")
    print(f"  Total time elapsed           : {elapsed:.1f} minutes")
    print(f"  MLflow parent run ID         : {parent_run_id}")
    if failed:
        print(f"  Failed pairs log             : {_FAILED_LOG}")
    print(f"{'='*56}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="DemandIQ — train all store-item models"
    )
    parser.add_argument(
        "--store", type=int, default=None,
        help="Store ID for single-pair mode (must be paired with --item)",
    )
    parser.add_argument(
        "--item", type=int, default=None,
        help="Item ID for single-pair mode (must be paired with --store)",
    )
    parser.add_argument(
        "--sequential", action="store_true",
        help="Fault-tolerant mode: catch per-pair errors, log to failed_pairs.log, continue",
    )
    parser.add_argument(
        "--start-store", type=int, default=None,
        metavar="STORE",
        help="Resume from this store (use with --start-item)",
    )
    parser.add_argument(
        "--start-item", type=int, default=None,
        metavar="ITEM",
        help="Resume from this item (use with --start-store)",
    )
    args = parser.parse_args()

    from src.load_data import get_all_series

    # ── Determine the pair list ───────────────────────────────────────────
    if args.store is not None and args.item is not None:
        pairs = [(args.store, args.item)]
    elif args.store is not None or args.item is not None:
        parser.error("Provide both --store and --item together, or neither.")
    else:
        pairs = get_all_series()

    # ── Apply resume filter ───────────────────────────────────────────────
    if args.start_store is not None or args.start_item is not None:
        if args.start_store is None or args.start_item is None:
            parser.error("Provide both --start-store and --start-item together.")
        pairs = _resume_pairs(pairs, args.start_store, args.start_item)
        if not pairs:
            print(
                f"No pairs found at or after Store {args.start_store}, "
                f"Item {args.start_item}. Nothing to do."
            )
            sys.exit(0)
        print(
            f"  Resuming from Store {args.start_store}, Item {args.start_item} "
            f"— {len(pairs)} pairs remaining"
        )

    _run(pairs, sequential=args.sequential)
