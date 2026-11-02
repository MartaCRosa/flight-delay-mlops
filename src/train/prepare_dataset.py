"""Load the train and test parquets, build the features and split train / validation / test.

- train (e.g. train_clean.parquet): the features + DelaySeverity, rows in time order.
- test (e.g. test.parquet): the most recent months, with the raw columns.
Both go through build_features (src/common_functions.py), so the splits come out ready for training.
"""

from pathlib import Path

import pandas as pd

from src.common_functions import build_features

TARGET = "DelaySeverity"
LABELS = {0: "on_time", 1: "moderate_delay", 2: "severe_delay"}   # the target stays 0/1/2: XGBoost needs numeric classes


def load_splits(val_frac: float, train_path: Path, test_path: Path) -> dict[str, pd.DataFrame]:
    """Return {"train", "val", "test"}, all with the built features + the target; the last val_frac of train is "val"."""
    train = pd.read_parquet(train_path)
    test = pd.read_parquet(test_path)

    # every column of the train parquet except the target is a feature; the test gets the same ones
    features = [c for c in train.columns if c != TARGET]
    train = build_features(train, features).assign(**{TARGET: train[TARGET]})
    test = build_features(test, features).assign(**{TARGET: test[TARGET]})

    cut = int(len(train) * (1 - val_frac))
    return {"train": train.iloc[:cut], "val": train.iloc[cut:], "test": test}
