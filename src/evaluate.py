"""Evaluates all models, prints a comparison table, and estimates business impact."""

import os
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PLOTS_DIR = os.path.join(_PROJECT_ROOT, "plots")

# Business impact constants
OVERSTOCK_COST_PER_UNIT = 2.0
STOCKOUT_COST_PER_UNIT = 5.0
DAYS_IN_YEAR = 365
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


def _naive_forecast(actuals: np.ndarray) -> np.ndarray:
    """Return a naïve baseline: repeat the last observed value for every step."""
    return np.full(len(actuals), actuals[0])


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def evaluate_all(
    results: Dict[str, Tuple[np.ndarray, float, float]],
    actuals: np.ndarray,
) -> Tuple[str, np.ndarray, float]:
    """Compare all models, print a ranking table, and estimate business savings.

    Args:
        results: Mapping of ``{model_name: (forecast_array, mape, rmse)}``.
        actuals: True sales for the 90-day test horizon (length 90).

    Returns:
        Tuple of ``(winner_name, winner_forecast, dollar_savings)``.
    """
    print(f"\n{'='*56}")
    print(f"  START: Model Evaluation")
    print(f"{'='*56}")

    # ------------------------------------------------------------------
    # Baseline: naïve forecast (last known value repeated)
    # ------------------------------------------------------------------
    naive_preds = _naive_forecast(actuals)
    baseline_mape = _mape(actuals, naive_preds)
    baseline_rmse = _rmse(actuals, naive_preds)

    # ------------------------------------------------------------------
    # Build comparison rows
    # ------------------------------------------------------------------
    rows = []
    for model_name, (forecast, mape, rmse) in results.items():
        vs_baseline = ((baseline_mape - mape) / baseline_mape) * 100
        rows.append({
            "model": model_name,
            "mape": mape,
            "rmse": rmse,
            "vs_baseline_pct": vs_baseline,
        })

    rows.sort(key=lambda r: r["mape"])
    winner = rows[0]

    # ------------------------------------------------------------------
    # Print comparison table
    # ------------------------------------------------------------------
    col_w = [14, 10, 10, 14]
    header = (
        f"  {'Model':<{col_w[0]}} {'MAPE (%)':>{col_w[1]}} "
        f"{'RMSE':>{col_w[2]}} {'vs Baseline':>{col_w[3]}}"
    )
    sep = "  " + "-" * (sum(col_w) + 6)

    print(f"\n  {'-'*50}")
    print(f"  MODEL COMPARISON  (baseline MAPE = {baseline_mape:.2f}%)")
    print(f"  {'-'*50}")
    print(header)
    print(sep)
    for r in rows:
        marker = " <- WINNER" if r["model"] == winner["model"] else ""
        print(
            f"  {r['model']:<{col_w[0]}} "
            f"{r['mape']:>{col_w[1]}.4f} "
            f"{r['rmse']:>{col_w[2]}.4f} "
            f"{r['vs_baseline_pct']:>{col_w[3]-1}.1f}%"
            f"{marker}"
        )
    print(sep)
    print(
        f"  {'Baseline (naïve)':<{col_w[0]}} "
        f"{baseline_mape:>{col_w[1]}.4f} "
        f"{baseline_rmse:>{col_w[2]}.4f} "
        f"{'0.0%':>{col_w[3]}}"
    )
    print(f"  {'-'*50}\n")

    # ------------------------------------------------------------------
    # Business impact calculation
    # ------------------------------------------------------------------
    avg_daily_sales = float(np.mean(actuals))
    best_mape = winner["mape"]

    # Units saved per day if forecast improves from baseline to best
    units_saved_per_day = (baseline_mape - best_mape) / 100.0 * avg_daily_sales
    avg_holding_cost = (OVERSTOCK_COST_PER_UNIT + STOCKOUT_COST_PER_UNIT) / 2.0
    dollar_savings = units_saved_per_day * avg_holding_cost * DAYS_IN_YEAR

    improvement_pct = ((baseline_mape - best_mape) / baseline_mape) * 100

    print(f"  Best model       : {winner['model'].upper()}")
    print(f"  Best MAPE        : {best_mape:.4f}%")
    print(f"  Baseline MAPE    : {baseline_mape:.2f}%")
    print(f"  Improvement      : {improvement_pct:.1f}%")
    print(f"  Avg daily sales  : {avg_daily_sales:.1f} units")
    print(f"  Units saved/day  : {units_saved_per_day:.2f}")
    print(f"\n  *** Estimated annual savings from improved forecast: "
          f"${dollar_savings:,.0f} ***\n")

    # ------------------------------------------------------------------
    # Save comparison bar chart
    # ------------------------------------------------------------------
    _save_comparison_chart(rows, baseline_mape)

    print(f"{'='*56}")
    print(f"  DONE: Evaluation complete\n")

    winner_forecast = results[winner["model"]][0]
    return winner["model"], winner_forecast, dollar_savings


# ---------------------------------------------------------------------------
# Chart helper
# ---------------------------------------------------------------------------

def _save_comparison_chart(
    rows: list,
    baseline_mape: float,
) -> None:
    """Save a horizontal bar chart comparing all models by MAPE.

    Bars below the baseline MAPE are drawn in green; bars above in red.
    Uses a dark Matplotlib theme consistent with the Streamlit app.

    Args:
        rows:          List of result dicts with 'model' and 'mape' keys.
        baseline_mape: MAPE of the naïve baseline forecast.
    """
    os.makedirs(_PLOTS_DIR, exist_ok=True)
    save_path = os.path.join(_PLOTS_DIR, "model_comparison.png")

    with plt.style.context("dark_background"):
        fig, ax = plt.subplots(figsize=(10, 5))
        fig.patch.set_facecolor("#0A0A0F")
        ax.set_facecolor("#111118")

        model_names = [r["model"].capitalize() for r in rows]
        mapes = [r["mape"] for r in rows]
        colors = ["#00C48C" if m < baseline_mape else "#FF4D4D" for m in mapes]

        bars = ax.barh(model_names, mapes, color=colors, edgecolor="#1E1E2E", height=0.55)

        # Baseline reference line
        ax.axvline(x=baseline_mape, color="#F0A500", linewidth=1.5,
                   linestyle="--", label=f"Baseline ({baseline_mape:.1f}%)")

        # Value labels
        for bar, m in zip(bars, mapes):
            ax.text(
                bar.get_width() + 0.1, bar.get_y() + bar.get_height() / 2,
                f"{m:.2f}%",
                va="center", ha="left",
                color="#F0F0F5", fontsize=10,
                fontfamily="monospace",
            )

        ax.set_xlabel("MAPE (%)", color="#4A4A60", fontsize=11)
        ax.set_title(
            "Model MAPE Comparison  (lower = better)",
            color="#F0F0F5", fontsize=13, pad=14,
        )
        ax.tick_params(colors="#4A4A60", labelsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#1E1E2E")
        ax.legend(
            loc="lower right", facecolor="#1E1E2E",
            edgecolor="#4A4A60", labelcolor="#F0F0F5",
        )
        ax.set_xlim(0, max(mapes) * 1.25)

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, facecolor=fig.get_facecolor())
        plt.close(fig)

    print(f"  Chart saved: {save_path}")
