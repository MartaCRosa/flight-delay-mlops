"""Load the training dataset and split it in time (train / validation / test).

The parquet is produced previously and is already ready to use:
- the selected features;
- DelaySeverity: the target (on_time / moderate_delay / severe_delay);
- FlightDate: only used for the split, not a model feature.

Usage:
    from src.train.prepare_dataset import load_dataset, split_temporal
    splits = split_temporal(load_dataset())
"""

from __future__ import annotations
from pathlib import Path
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = REPO_ROOT / "data" / "processed" / "flights_train.parquet"

TARGET = "DelaySeverity"
DATE_COL = "FlightDate"

# Temporal split
VAL_START = pd.Timestamp("2023-07-01")   # validation (early stopping): Jul to Sep 2023
TEST_START = pd.Timestamp("2023-10-01")  # test: from Oct 2023 onwards


def load_dataset(path: Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Read the training parquet."""
    return pd.read_parquet(path)


def split_temporal(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Split by FlightDate into {"train", "val", "test"}."""
    date = pd.to_datetime(df[DATE_COL])
    return {
        "train": df[date < VAL_START],
        "val": df[(date >= VAL_START) & (date < TEST_START)],
        "test": df[date >= TEST_START],
    }
