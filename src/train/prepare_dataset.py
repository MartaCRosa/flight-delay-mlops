"""Load the training and test datasets and split train / validation / test.

Both parquets are produced in pre-processing:
- train (default train_clean.parquet): the features + DelaySeverity, rows in time order.
  Its last rows (val_frac, set in train.py) are the validation set (early stopping).
- test (test.parquet): the most recent months, with the raw columns.
  Only the training columns are kept.
DelaySeverity stays as 0/1/2 (XGBoost needs numeric classes); LABELS has their names.

Usage:
    from src.train.prepare_dataset import load_splits
    splits = load_splits(val_frac=0.15)
"""

from __future__ import annotations
from pathlib import Path
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRAIN_PATH = REPO_ROOT / "data" / "processed" / "train_clean.parquet"
DEFAULT_TEST_PATH = REPO_ROOT / "data" / "processed" / "test.parquet"

TARGET = "DelaySeverity"
LABELS = {0: "on_time", 1: "moderate_delay", 2: "severe_delay"}


# Used to convert the raw HHMM times in the test set to minutes since midnight.
def hhmm_to_minutes(t: pd.Series) -> pd.Series:
    #HHMM -> minutes since midnight (2400 -> 0)
    t = t % 2400
    return (t // 100) * 60 + t % 100


def load_splits(val_frac: float, train_path: Path = DEFAULT_TRAIN_PATH, test_path: Path = DEFAULT_TEST_PATH) -> dict[str, pd.DataFrame]:
    """Return {"train", "val", "test"}, all with the training columns; the last val_frac of train is "val"."""
    train = pd.read_parquet(train_path)
    test = pd.read_parquet(test_path)

    # the test has the raw times: derive the same columns as the notebook, then keep the training ones
    test["CRSDepMinutes"] = hhmm_to_minutes(test["CRSDepTime"])
    test["CRSArrMinutes"] = hhmm_to_minutes(test["CRSArrTime"])
    test = test[train.columns]

    cut = int(len(train) * (1 - val_frac))
    return {"train": train.iloc[:cut], "val": train.iloc[cut:], "test": test}
