"""AvgDepDelay: the average departure delay at the origin airport at the scheduled departure time of each flight.

Runs after preprocess.py and before feature_selection.py. Reads datasets/processed/flights_clean.parquet and writes,
to datasets/processed/:
    flights_plus_delays.parquet     the clean rows + AvgDepDelay (DepDelay removed: scenario A)
    train.parquet, test.parquet     temporal split (~15% most recent months = test), + ym and DelaySeverity

The split comes after the feature: AvgDepDelay is computed over all the rows in one timeline, so the first flights
of the test months still see the departures of the last train days.

Idea: when the planes leaving an airport are late, the next ones tend to be late too (congestion, crews, gates).
For a flight scheduled to leave airport O at time t:

    AvgDepDelay = mean DepDelay of the flights that actually took off from O in [t - window, t)

Only flights that had already taken off at t are counted: a flight whose actual departure is at or after t
(even one scheduled before t) has not left yet, so its delay is not known at t.
The flight itself is never counted (an early departure would otherwise leak its own DepDelay).
No departures in the window -> NaN (XGBoost handles missing values).

No DepTime is needed: the actual departure time is CRSDepTime + DepDelay (BTS defines DepDelay as DepTime - CRSDepTime,
in minutes, already across midnight). Both are in the origin's local time, which is the same for every flight
compared, since they all leave from the same airport. Only the clean flights are used, so cancelled and diverted
flights (removed by preprocess.py) do not count, although diverted ones did take off (~0.3% of the flights).

The computation itself is avg_dep_delay in src/common_functions.py: the API runs the same code over the flights of each
/classify request, with the same window (AVG_DEP_DELAY_WINDOW).

Usage (from the repository root):
    python -m src.data.past_delays
    python -m src.data.past_delays --window 60
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from src.common_functions import AVG_DEP_DELAY_WINDOW, avg_dep_delay
from src.data.preprocess import split

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_IN_PATH = REPO_ROOT / "datasets" / "processed" / "flights_clean.parquet"
DEFAULT_OUT_DIR = REPO_ROOT / "datasets" / "processed"

FEATURE = "AvgDepDelay"

log = logging.getLogger("past_delays")


def run(in_path: Path, out_dir: Path, window: int = AVG_DEP_DELAY_WINDOW) -> None:
    df = pd.read_parquet(in_path)
    log.info("Loaded %s | %s rows x %d columns", in_path, f"{df.shape[0]:,}", df.shape[1])

    df[FEATURE] = avg_dep_delay(df, window)
    log.info("%s (window %d min): %.1f%% missing | %s", FEATURE, window, 100 * df[FEATURE].isna().mean(),
             df[FEATURE].describe().round(2).to_dict())
    df = df.drop(columns=["DepDelay"])   # only known after departure (scenario A): not a feature

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "flights_plus_delays.parquet"
    df.to_parquet(out_path, index=False)
    log.info("Saved %s | %s rows x %d columns", out_path, f"{len(df):,}", df.shape[1])

    split(df, out_dir)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--window", type=int, default=AVG_DEP_DELAY_WINDOW,
                   help="minutes of past departures averaged (the API always uses AVG_DEP_DELAY_WINDOW: only change it to experiment)")
    p.add_argument("--input", type=Path, default=DEFAULT_IN_PATH)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(args.input, args.out_dir, args.window)
    return 0


if __name__ == "__main__":
    sys.exit(main())
