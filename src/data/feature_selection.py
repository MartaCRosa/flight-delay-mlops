"""Temporal train / test split, DelaySeverity target and the feature-selected training sets.

Same steps as notebooks/02_feature_selection.ipynb (without the plots / redundancy analysis):
reads flights_clean.parquet and writes to data/processed/:
    train.parquet, test.parquet     temporal split (~15% most recent months = test), raw columns + target
    train_clean.parquet             CLEAN_COLS + DelaySeverity
    train_selected.parquet          SELECTED_COLS + DelaySeverity (after removing redundant features)

Usage (from the repository root):
    python -m src.data.feature_selection
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.common_functions import build_features

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_IN_PATH = REPO_ROOT / "data" / "processed" / "flights_clean.parquet"
DEFAULT_OUT_DIR = REPO_ROOT / "data" / "processed"

TEST_FRAC = 0.15

TARGET = "DelaySeverity"
CLASSES = [0, 1, 2]
CLASS_NAMES = {0: "On time", 1: "Moderate", 2: "Severe"}
# ArrDelay (minutes): On time < 15 | Moderate 15 to < 60 | Severe >= 60
DELAY_BINS = [-np.inf, 15, 60, np.inf]

# All candidate features except the ones with too high cardinality (Tail_Number, Flight_Number).
# Year is left out: it only serves the temporal split and does not generalise to future years.
CLEAN_COLS = [
    "DayofMonth", "Month", "Quarter", "DayOfWeek", "CRSDepMinutes", "CRSArrMinutes",
    "Origin", "Dest", "DOT_ID_Reporting_Airline", "Distance", "CRSElapsedTime",
    "OriginWac", "DestWac", "OriginCityMarketID", "DestCityMarketID",
]

# Conclusions of the redundancy analysis (standardized covariance + Cramér's V):
# - CRSElapsedTime ~ Distance -> keep Distance
# - Quarter ~ Month -> keep Month
# - Origin / OriginCityMarketID / OriginWac are nested (same for Dest) -> keep Origin and Dest
SELECTED_COLS = [
    "DayofMonth", "Month", "DayOfWeek", "CRSDepMinutes", "CRSArrMinutes",
    "Origin", "Dest", "DOT_ID_Reporting_Airline", "Distance",
]

log = logging.getLogger("feature_selection")


# Used to split by whole months: the most recent ~test_frac of the rows go to test (no temporal leakage)
def temporal_split(df: pd.DataFrame, test_frac: float = TEST_FRAC) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train, test), both with a "ym" column (Year*100 + Month)."""
    ym_all = df["Year"].astype("int64").to_numpy() * 100 + df["Month"].astype("int64").to_numpy()

    # cut month: the ym value below which ~(1 - test_frac) of the rows are
    cutoff_ym = int(np.quantile(ym_all, 1 - test_frac, method="lower"))

    # the cut month goes to train or to test, whichever leaves the test closer to test_frac
    train_mask = ym_all < cutoff_ym
    frac_test_before = 1 - train_mask.mean()
    frac_test_after = (ym_all > cutoff_ym).mean()
    if abs(frac_test_after - test_frac) < abs(frac_test_before - test_frac):
        train_mask = ym_all <= cutoff_ym

    train = df[train_mask].reset_index(drop=True)
    test = df[~train_mask].reset_index(drop=True)
    train["ym"] = ym_all[train_mask]
    test["ym"] = ym_all[~train_mask]
    return train, test


# Used to turn ArrDelay (minutes) into the 3 severity classes
def delay_severity(arr_delay: pd.Series) -> pd.Series:
    return pd.cut(arr_delay, bins=DELAY_BINS, labels=CLASSES, right=False).astype(int)


def run(in_path: Path, out_dir: Path) -> None:
    df = pd.read_parquet(in_path)
    log.info("Loaded %s | %s rows x %d columns", in_path, f"{df.shape[0]:,}", df.shape[1])

    train, test = temporal_split(df)
    del df
    for name, part in [("Train", train), ("Test", test)]:
        log.info("%-5s %s rows | ym %d -> %d", name, f"{len(part):,}", part["ym"].min(), part["ym"].max())

    train[TARGET] = delay_severity(train["ArrDelay"])
    test[TARGET] = delay_severity(test["ArrDelay"])

    dist = train[TARGET].map(CLASS_NAMES).value_counts(normalize=True).round(4)
    log.info("Class distribution (train): %s", dist.to_dict())

    out_dir.mkdir(parents=True, exist_ok=True)
    # test is saved with the raw columns: prepare_dataset.py builds its features when training
    train.to_parquet(out_dir / "train.parquet", index=False)
    test.to_parquet(out_dir / "test.parquet", index=False)

    # HHMM times -> minutes since midnight, nominal IDs -> text (same as at serving time)
    for name, cols in [("train_clean", CLEAN_COLS), ("train_selected", SELECTED_COLS)]:
        path = out_dir / f"{name}.parquet"
        build_features(train, cols).assign(**{TARGET: train[TARGET]}).to_parquet(path, index=False)
        log.info("Saved %s | %s rows x %d features + target", path, f"{len(train):,}", len(cols))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, default=DEFAULT_IN_PATH)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(args.input, args.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
