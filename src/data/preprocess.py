"""Clean the monthly raw CSVs into datasets/processed/flights_clean.parquet.

Same steps as notebooks/01_preprocessing.ipynb: drop cancelled / diverted flights, drop the
post-departure columns (scenario A), drop rows with NaN, sort by time and keep ArrDelay as the target.
DepDelay is the exception: it stays, because past_delays.py builds PrevDayDepDelay from it and then removes it.

Writes:
    flights_clean.parquet           all the clean rows, raw columns + DepDelay + ArrDelay

The DelaySeverity target and the temporal split (temporal_split, delay_severity below) are applied by
past_delays.py, after PrevDayDepDelay is computed over all the rows.

Usage (from the repository root; the years of the pipeline are in dvc.yaml, which runs this script with "dvc repro"):
    python -m src.data.preprocess --years 2022 2023
    python -m src.data.preprocess --years 2022 --months 1 2
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_DIR = REPO_ROOT / "datasets" / "raw"
DEFAULT_OUT_DIR = REPO_ROOT / "datasets" / "processed"

# Only known after departure: removed for scenario A (prediction before departure).
SCENARIO_B_COLS = ["DepDelay", "TaxiOut"]
# Scenario B columns kept for now: past_delays.py needs DepDelay of the earlier flights, then removes it.
KEEP_FOR_FEATURES = ["DepDelay"]

# Nominal IDs stored as numbers in the raw CSVs.
ID_COLS = ["DOT_ID_Reporting_Airline", "OriginCityMarketID", "DestCityMarketID", "OriginWac", "DestWac"]

TEST_FRAC = 0.15

TARGET = "DelaySeverity"
CLASSES = [0, 1, 2]
CLASS_NAMES = {0: "On time", 1: "Moderate", 2: "Severe"}
# ArrDelay (minutes): On time < 15 | Moderate 15 to < 60 | Severe >= 60
DELAY_BINS = [-np.inf, 15, 60, np.inf]

log = logging.getLogger("preprocess")


# Used to join the monthly CSVs downloaded by src/data/download.py
def load_raw(years: list[int], months: list[int], raw_dir: Path = DEFAULT_RAW_DIR) -> pd.DataFrame:
    files = [raw_dir / f"{y}_{m:02d}.csv" for y in years for m in months]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError(f"Missing files in {raw_dir}: {missing}")
    return pd.concat((pd.read_csv(f, low_memory=False) for f in files), ignore_index=True)


# Used to clean the raw rows and split the features from the target
def basic_preprocess(df: pd.DataFrame, drop_scenario_b_cols: bool = True) -> tuple[pd.DataFrame, pd.Series, dict[str, int]]:
    """Return (X, y, log of rows left after each step). The original df is not changed."""
    df = df.copy()
    steps = {"start": len(df)}

    # cancelled and diverted flights have no ArrDelay; the flags are not needed after filtering
    df = df[(df["Cancelled"] == 0) & (df["Diverted"] == 0)]
    df = df.drop(columns=["Cancelled", "Diverted"])
    steps["after_cancelled_diverted"] = len(df)

    if drop_scenario_b_cols:
        df = df.drop(columns=[c for c in SCENARIO_B_COLS if c not in KEEP_FOR_FEATURES])

    df = df.dropna()
    steps["after_dropna"] = len(df)

    # the date is already in Year / Month / DayofMonth
    df = df.drop(columns=["FlightDate"])

    # time order (stable, keeps the relative order within the same scheduled time)
    df = df.sort_values(["Year", "Month", "DayofMonth", "CRSDepTime"], kind="stable")

    y = df["ArrDelay"]
    X = df.drop(columns=["ArrDelay"])
    return X.reset_index(drop=True), y.reset_index(drop=True), steps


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


def run(years: list[int], months: list[int], raw_dir: Path, out_dir: Path) -> None:
    df = load_raw(years, months, raw_dir)
    log.info("Raw: %s rows x %d columns", f"{df.shape[0]:,}", df.shape[1])

    X, y, steps = basic_preprocess(df)
    del df
    prev = None
    for step, n in steps.items():
        log.info("%-26s %12s%s", step, f"{n:,}", f"   (-{prev - n:,})" if prev is not None else "")
        prev = n

    X[ID_COLS] = X[ID_COLS].astype("category")
    clean = X.assign(ArrDelay=y)
    del X, y

    out_dir.mkdir(parents=True, exist_ok=True)
    clean_path = out_dir / "flights_clean.parquet"
    clean.to_parquet(clean_path, index=False)
    log.info("Saved %s | %s rows x %d columns", clean_path, f"{len(clean):,}", clean.shape[1])


def split(df: pd.DataFrame, out_dir: Path) -> None:
    """Add DelaySeverity, split in time and write train.parquet / test.parquet (used by past_delays.py)."""
    train, test = temporal_split(df)
    train[TARGET] = delay_severity(train["ArrDelay"])
    test[TARGET] = delay_severity(test["ArrDelay"])

    dist = train[TARGET].map(CLASS_NAMES).value_counts(normalize=True).round(4)
    log.info("Class distribution (train): %s", dist.to_dict())

    # both keep the raw columns: feature_selection.py / train.py build the features
    for name, part in [("train", train), ("test", test)]:
        path = out_dir / f"{name}.parquet"
        part.to_parquet(path, index=False)
        log.info("Saved %s | %s rows | ym %d -> %d", path, f"{len(part):,}", part["ym"].min(), part["ym"].max())


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--years", type=int, nargs="+", required=True)
    p.add_argument("--months", type=int, nargs="+", default=list(range(1, 13)))
    p.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        run(args.years, args.months, args.raw_dir, args.out_dir)
    except FileNotFoundError as exc:
        log.error("Failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
