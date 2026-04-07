"""Loads and prepares the Kaggle Store Item Demand Forecasting dataset for modeling."""

import os
from typing import List, Tuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DATA_DIR = os.path.join(_PROJECT_ROOT, "data")
_DEFAULT_CSV = os.path.join(_DATA_DIR, "train.csv")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_and_prepare(
    store: int = 1,
    item: int = 1,
    data_path: str = None,
) -> pd.DataFrame:
    """Load and prepare a single store-item time series, filling any date gaps.

    Reads ``data/train.csv``, filters to the requested store-item pair, creates
    a contiguous daily date range, and forward-fills any missing sales values.

    Args:
        store: Store ID to filter (default 1).
        item:  Item ID to filter (default 1).
        data_path: Absolute path to ``train.csv``. Defaults to
            ``<project_root>/data/train.csv``.

    Returns:
        DataFrame with columns ``[date, sales, store, item]``, sorted by date,
        with no gaps in the date range.

    Raises:
        FileNotFoundError: If the CSV file does not exist at ``data_path``.
    """
    print(f"\n{'='*56}")
    print(f"  START: Loading data - Store {store}, Item {item}")
    print(f"{'='*56}")

    if data_path is None:
        data_path = _DEFAULT_CSV

    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Dataset not found at '{data_path}'.\n"
            "Download it with:\n"
            "  kaggle competitions download -c demand-forecasting-kernels-only -p data/\n"
            "  unzip data/demand-forecasting-kernels-only.zip -d data/"
        )

    raw = pd.read_csv(data_path, parse_dates=["date"])

    df = raw[(raw["store"] == store) & (raw["item"] == item)].copy()
    df = df.sort_values("date").reset_index(drop=True)
    df = df[["date", "sales", "store", "item"]]

    # Build a contiguous date range and detect gaps
    full_range = pd.date_range(start=df["date"].min(), end=df["date"].max(), freq="D")
    missing_dates = full_range.difference(df["date"])

    if len(missing_dates) > 0:
        print(f"  [!] {len(missing_dates)} missing date(s) detected - forward-filling")
        gap_df = pd.DataFrame({
            "date": missing_dates,
            "store": store,
            "item": item,
            "sales": np.nan,
        })
        df = (
            pd.concat([df, gap_df], ignore_index=True)
            .sort_values("date")
            .reset_index(drop=True)
        )
        df["sales"] = df["sales"].ffill().bfill()
    else:
        print("  [ok] No missing dates found in series")

    df["sales"] = df["sales"].astype(float)

    print(f"  Date range : {df['date'].min().date()} -> {df['date'].max().date()}")
    print(f"  Total rows : {len(df):,}")
    print(f"  Sales (min): {df['sales'].min():.0f}")
    print(f"  Sales (max): {df['sales'].max():.0f}")
    print(f"  Sales (avg): {df['sales'].mean():.1f}")
    print(f"{'='*56}")
    print(f"  DONE: Data ready\n")

    return df


def get_all_series(data_path: str = None) -> List[Tuple[int, int]]:
    """Return every unique (store, item) combination present in the dataset.

    Args:
        data_path: Absolute path to ``train.csv``. Defaults to
            ``<project_root>/data/train.csv``.

    Returns:
        Sorted list of ``(store, item)`` tuples.
    """
    if data_path is None:
        data_path = _DEFAULT_CSV

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at '{data_path}'.")

    df = pd.read_csv(data_path, usecols=["store", "item"])
    pairs = sorted(set(zip(df["store"], df["item"])))
    print(f"  Found {len(pairs):,} unique store-item combinations")
    return pairs
