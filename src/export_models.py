"""Exports the best model's metadata to a JSON file for deployment consumption."""

import json
import os
from datetime import date

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MODELS_DIR = os.path.join(_PROJECT_ROOT, "models")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def export_for_deployment(
    winner_name: str,
    mape: float,
    rmse: float,
    dollar_savings: float,
    store: int = 1,
    item: int = 1,
    baseline_mape: float = None,
) -> dict:
    """Write a ``best_model_info.json`` metadata file for the winning model.

    Loads no model objects — simply writes a JSON summary that the Streamlit
    app and any downstream consumers can read to discover which model to use
    and what performance to expect.

    Args:
        winner_name:    Name of the best-performing model (e.g. ``"ensemble"``).
        mape:           Best model's MAPE on the 90-day test horizon.
        rmse:           Best model's RMSE on the 90-day test horizon.
        dollar_savings: Estimated annual dollar savings over naïve baseline.
        store:          Store ID the models were trained on.
        item:           Item ID the models were trained on.
        baseline_mape:  Naïve baseline MAPE (optional; stored for reference).

    Returns:
        The metadata dict that was serialised to JSON.
    """
    print(f"\n{'='*56}")
    print(f"  START: Export for Deployment")
    print(f"{'='*56}")

    os.makedirs(_MODELS_DIR, exist_ok=True)

    # Determine the path of the best model artifact
    model_file_map = {
        "prophet":  f"prophet_s{store}_i{item}.pkl",
        "arima":    f"arima_s{store}_i{item}.pkl",
        "xgboost":  f"xgb_s{store}_i{item}.pkl",
        "lstm":     f"lstm_s{store}_i{item}.pt",
        "ensemble": f"prophet_s{store}_i{item}.pkl",  # ensemble has no single file
    }
    model_filename = model_file_map.get(winner_name.lower(), f"{winner_name}_s{store}_i{item}.pkl")
    model_path = os.path.join(_MODELS_DIR, model_filename)

    metadata = {
        "best_model": winner_name,
        "mape": round(float(mape), 4),
        "rmse": round(float(rmse), 4),
        "baseline_mape": round(float(baseline_mape), 4) if baseline_mape is not None else None,
        "trained_on": str(date.today()),
        "store": store,
        "item": item,
        "dollar_savings": round(float(dollar_savings), 2),
        "forecast_horizon": 90,
        "model_file": model_filename,
    }

    metadata_path = os.path.join(_MODELS_DIR, "best_model_info.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"  Best model   : {winner_name.upper()}")
    print(f"  MAPE         : {mape:.4f}%")
    print(f"  RMSE         : {rmse:.4f}")
    print(f"  Est. savings : ${dollar_savings:,.0f} / year")
    print(f"  Model file   : {model_path}")
    print(f"  Metadata     : {metadata_path}")

    if os.path.exists(model_path):
        size_kb = os.path.getsize(model_path) / 1024
        print(f"  Model size   : {size_kb:.1f} KB")
    else:
        print(f"  [!] Model file not found at {model_path} - train first")

    print(f"{'='*56}")
    print(f"  DONE: Deployment metadata written\n")

    return metadata
