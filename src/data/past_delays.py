"""PrevDayDepDelay: the average departure delay at the origin airport on the day before each flight.

Runs after preprocess.py and before feature_selection.py. Reads datasets/processed/flights_clean.parquet and writes,
to datasets/processed/:
    flights_plus_delays.parquet     the clean rows + PrevDayDepDelay (DepDelay removed: scenario A)
    train.parquet, test.parquet     temporal split (~15% most recent months = test), + ym and DelaySeverity

The split comes after the feature: it is computed over all the rows in one timeline, so the first test day still
sees the delays of the last train day.

Idea: when the planes leaving an airport are late, the next ones tend to be late too (weather, congestion, crews).
For a flight scheduled to leave airport O on day D:

    PrevDayDepDelay = mean DepDelay of the flights scheduled to leave O on day D - PREV_DAY_LAG

The previous day and not the last hours, because that is what the API can know: the leaderboard sends the real
DEP_DELAY of its flights to /labels about a day after asking for them. No flights from O on that day -> NaN (XGBoost
handles missing values). Only the clean flights are used, so cancelled and diverted flights do not count.

The computation itself is prev_day_dep_delay in src/common_functions.py, so the API can run the same code.

Usage (from the repository root):
    python -m src.data.past_delays
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from src.common_functions import PREV_DAY_LAG, prev_day_dep_delay
from src.data.preprocess import split

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_IN_PATH = REPO_ROOT / "datasets" / "processed" / "flights_clean.parquet"
DEFAULT_OUT_DIR = REPO_ROOT / "datasets" / "processed"

FEATURE = "PrevDayDepDelay"

log = logging.getLogger("past_delays")


def run(in_path: Path, out_dir: Path) -> None:
    df = pd.read_parquet(in_path)
    log.info("Loaded %s | %s rows x %d columns", in_path, f"{df.shape[0]:,}", df.shape[1])

    df[FEATURE] = prev_day_dep_delay(df, df)
    log.info("%s (lag %d day): %.1f%% missing | %s", FEATURE, PREV_DAY_LAG, 100 * df[FEATURE].isna().mean(),
             df[FEATURE].describe().round(2).to_dict())
    df = df.drop(columns=["DepDelay"])   # only known after departure (scenario A): not a feature

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "flights_plus_delays.parquet"
    df.to_parquet(out_path, index=False)
    log.info("Saved %s | %s rows x %d columns", out_path, f"{len(df):,}", df.shape[1])

    split(df, out_dir)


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
