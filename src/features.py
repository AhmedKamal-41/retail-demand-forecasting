"""Adds time, lag, and rolling statistical features to a daily sales DataFrame."""

from typing import List

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Feature sets (used as references elsewhere in the pipeline)
# ---------------------------------------------------------------------------
TIME_FEATURES: List[str] = [
    "day_of_week",
    "month",
    "quarter",
    "day_of_year",
    "week_of_year",
    "is_weekend",
    "is_month_start",
    "is_month_end",
]

LAG_FEATURES: List[str] = [
    "lag_7",
    "lag_14",
    "lag_28",
    "lag_365",
]

ROLLING_FEATURES: List[str] = [
    "rolling_mean_7",
    "rolling_mean_28",
    "rolling_std_7",
    "rolling_mean_365",
]

ALL_FEATURES: List[str] = TIME_FEATURES + LAG_FEATURES + ROLLING_FEATURES


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add time, lag, and rolling features to a daily sales DataFrame.

    The input DataFrame must have at least ``date`` and ``sales`` columns.
    Rows with NaN values introduced by lag windows are dropped. The original
    DataFrame is not modified.

    Args:
        df: Daily sales DataFrame produced by :func:`src.load_data.load_and_prepare`.

    Returns:
        New DataFrame with all original columns plus the engineered feature
        columns; NaN rows from lag creation are removed.
    """
    out = df.copy()
    out = out.sort_values("date").reset_index(drop=True)
    dt = out["date"].dt

    # ------------------------------------------------------------------
    # Time features
    # ------------------------------------------------------------------
    out["day_of_week"] = dt.dayofweek.astype(np.int8)           # 0=Monday
    out["month"] = dt.month.astype(np.int8)
    out["quarter"] = dt.quarter.astype(np.int8)
    out["day_of_year"] = dt.dayofyear.astype(np.int16)
    out["week_of_year"] = dt.isocalendar().week.astype(np.int8)
    out["is_weekend"] = (dt.dayofweek >= 5).astype(np.int8)
    out["is_month_start"] = dt.is_month_start.astype(np.int8)
    out["is_month_end"] = dt.is_month_end.astype(np.int8)

    # ------------------------------------------------------------------
    # Lag features  (shift by N days)
    # ------------------------------------------------------------------
    out["lag_7"] = out["sales"].shift(7)
    out["lag_14"] = out["sales"].shift(14)
    out["lag_28"] = out["sales"].shift(28)
    out["lag_365"] = out["sales"].shift(365)

    # ------------------------------------------------------------------
    # Rolling statistics  (min_periods ensures no silent NaNs)
    # ------------------------------------------------------------------
    out["rolling_mean_7"] = (
        out["sales"].shift(1).rolling(window=7, min_periods=7).mean()
    )
    out["rolling_mean_28"] = (
        out["sales"].shift(1).rolling(window=28, min_periods=28).mean()
    )
    out["rolling_std_7"] = (
        out["sales"].shift(1).rolling(window=7, min_periods=7).std()
    )
    out["rolling_mean_365"] = (
        out["sales"].shift(1).rolling(window=365, min_periods=365).mean()
    )

    # Drop rows that have any NaN from lag / rolling creation
    rows_before = len(out)
    out = out.dropna(subset=ALL_FEATURES).reset_index(drop=True)
    rows_dropped = rows_before - len(out)

    n_new = len(ALL_FEATURES)
    print(
        f"  Features added : {n_new} "
        f"({len(TIME_FEATURES)} time / {len(LAG_FEATURES)} lag / {len(ROLLING_FEATURES)} rolling)"
    )
    print(f"  Rows dropped   : {rows_dropped:,} (NaN from lag windows)")
    print(f"  Rows remaining : {len(out):,}")

    return out


def get_feature_columns() -> List[str]:
    """Return the list of all engineered feature column names.

    Returns:
        List of feature column name strings.
    """
    return ALL_FEATURES.copy()
