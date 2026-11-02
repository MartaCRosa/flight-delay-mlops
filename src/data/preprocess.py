"""Join the monthly raw CSVs and clean them into data/processed/flights_clean.parquet.

Same steps as notebooks/01_preprocessing.ipynb: drop cancelled / diverted flights, drop the
post-departure columns (scenario A), drop rows with NaN, sort by time and keep ArrDelay as the target.

Usage (from the repository root):
    python -m src.data.preprocess
    python -m src.data.preprocess --years 2022 --months 1 2
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_DIR = REPO_ROOT / "data" / "raw"
DEFAULT_OUT_PATH = REPO_ROOT / "data" / "processed" / "flights_clean.parquet"

DEFAULT_YEARS = [2022, 2023]

# Only known after departure: removed for scenario A (prediction before departure).
SCENARIO_B_COLS = ["DepDelay", "TaxiOut"]

# Nominal IDs stored as numbers in the raw CSVs.
ID_COLS = ["DOT_ID_Reporting_Airline", "OriginCityMarketID", "DestCityMarketID", "OriginWac", "DestWac"]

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
        df = df.drop(columns=SCENARIO_B_COLS)

    df = df.dropna()
    steps["after_dropna"] = len(df)

    # the date is already in Year / Month / DayofMonth
    df = df.drop(columns=["FlightDate"])

    # time order (stable, keeps the relative order within the same scheduled time)
    df = df.sort_values(["Year", "Month", "DayofMonth", "CRSDepTime"], kind="stable")

    y = df["ArrDelay"]
    X = df.drop(columns=["ArrDelay"])
    return X.reset_index(drop=True), y.reset_index(drop=True), steps


def run(years: list[int], months: list[int], raw_dir: Path, out_path: Path) -> Path:
    df = load_raw(years, months, raw_dir)
    log.info("Raw: %s rows x %d columns", f"{df.shape[0]:,}", df.shape[1])

    X, y, steps = basic_preprocess(df)
    prev = None
    for step, n in steps.items():
        log.info("%-26s %12s%s", step, f"{n:,}", f"   (-{prev - n:,})" if prev is not None else "")
        prev = n

    X[ID_COLS] = X[ID_COLS].astype("category")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    X.assign(ArrDelay=y).to_parquet(out_path, index=False)
    log.info("Saved %s | %s rows x %d columns", out_path, f"{len(X):,}", X.shape[1] + 1)
    return out_path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--years", type=int, nargs="+", default=DEFAULT_YEARS)
    p.add_argument("--months", type=int, nargs="+", default=list(range(1, 13)))
    p.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        run(args.years, args.months, args.raw_dir, args.out)
    except FileNotFoundError as exc:
        log.error("Failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
