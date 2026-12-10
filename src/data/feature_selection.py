"""Feature-selected training sets, built from datasets/processed/train.parquet (output of preprocess.py).

Same steps as notebooks/02_feature_selection.ipynb (without the plots / redundancy analysis).
Writes to datasets/processed/:
    train_clean.parquet             CLEAN_COLS + DelaySeverity
    train_selected.parquet          SELECTED_COLS + DelaySeverity (after removing redundant features)
The test set is not used here: train.py builds its features when training.

Usage (from the repository root):
    python -m src.data.feature_selection
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from src.common_functions import build_features

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_IN_PATH = REPO_ROOT / "datasets" / "processed" / "train.parquet"
DEFAULT_OUT_DIR = REPO_ROOT / "datasets" / "processed"

TARGET = "DelaySeverity"

# All candidate features except the ones with too high cardinality (Tail_Number, Flight_Number).
# Year is left out: it only serves the temporal split and does not generalise to future years.
CLEAN_COLS = [
    "DayofMonth", "Month", "Quarter", "DayOfWeek", "CRSDepMinutes", "CRSArrMinutes",
    "Origin", "Dest", "DOT_ID_Reporting_Airline", "Distance", "CRSElapsedTime",
    "OriginWac", "DestWac", "OriginCityMarketID", "DestCityMarketID",
    "PrevDayDepDelay",   # computed by past_delays.py: average departure delay at the origin on the previous day
]

# Conclusions of the redundancy analysis (standardized covariance + Cramér's V):
# - CRSElapsedTime ~ Distance -> keep Distance
# - Quarter ~ Month -> keep Month
# - Origin / OriginCityMarketID / OriginWac are nested (same for Dest) -> keep Origin and Dest
SELECTED_COLS = [
    "DayofMonth", "Month", "DayOfWeek", "CRSDepMinutes", "CRSArrMinutes",
    "Origin", "Dest", "DOT_ID_Reporting_Airline", "Distance", "PrevDayDepDelay",
]

log = logging.getLogger("feature_selection")


def run(in_path: Path, out_dir: Path) -> None:
    train = pd.read_parquet(in_path)
    log.info("Loaded %s | %s rows x %d columns", in_path, f"{train.shape[0]:,}", train.shape[1])

    out_dir.mkdir(parents=True, exist_ok=True)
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
