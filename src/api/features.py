"""The model input of a /classify request: used by the API (app.py) and by the monitoring (monitor.py), so the drift
is measured on exactly what the model sees."""
import json
import threading
from pathlib import Path
from typing import Any

import pandas as pd

from src.common_functions import build_features, prev_day_dep_delay

# The leaderboard sends the original BTS names (UPPER_SNAKE); our data and model use the PREZIP names.
# These are the fields the API can use; the other fields of the request are ignored.
PREZIP_NAMES = {
    "YEAR": "Year", "QUARTER": "Quarter", "MONTH": "Month", "DAY_OF_MONTH": "DayofMonth", "DAY_OF_WEEK": "DayOfWeek",
    "OP_CARRIER_AIRLINE_ID": "DOT_ID_Reporting_Airline", "TAIL_NUM": "Tail_Number",
    "OP_CARRIER_FL_NUM": "Flight_Number_Reporting_Airline",
    "ORIGIN": "Origin", "ORIGIN_CITY_MARKET_ID": "OriginCityMarketID", "ORIGIN_WAC": "OriginWac",
    "DEST": "Dest", "DEST_CITY_MARKET_ID": "DestCityMarketID", "DEST_WAC": "DestWac",
    "CRS_DEP_TIME": "CRSDepTime", "CRS_ARR_TIME": "CRSArrTime",
    "CRS_ELAPSED_TIME": "CRSElapsedTime", "DISTANCE": "Distance",
}

# Columns of a flight that PrevDayDepDelay needs: where and when it leaves, and its real delay once /labels sends it.
PAST_COLUMNS = ["Origin", "Year", "Month", "DayofMonth", "DepDelay"]


# The real departure delays of the live flights, which the leaderboard sends to /labels about a day after /classify.
# PrevDayDepDelay is computed from them (prev_day_dep_delay in common_functions.py, the same code as in training).
class PastDelays:
    def __init__(self) -> None:
        self.flights: dict[str, pd.DataFrame] = {}   # request_id -> PAST_COLUMNS of its flights (DepDelay null until /labels)
        self.past: pd.DataFrame | None = None        # all of them in one table, rebuilt after new labels
        self.lock = threading.Lock()                 # the API answers requests in parallel threads

    # Used to keep where and when the flights of a live request leave (a request already known is kept as it is)
    def add_request(self, request_id: str | None, instances: list[dict[str, Any]]) -> None:
        if request_id is None:
            return
        flights = pd.DataFrame(instances, dtype=object).rename(columns=PREZIP_NAMES)
        flights = flights.reindex(columns=PAST_COLUMNS[:-1]).assign(DepDelay=None)
        with self.lock:
            self.flights.setdefault(request_id, flights)

    # Used to add the real DEP_DELAY that came to /labels, in the order of the flights of the request
    def add_labels(self, request_id: str | None, outcomes: Any) -> None:
        with self.lock:
            flights = self.flights.get(request_id)
            if flights is None or not isinstance(outcomes, list) or len(outcomes) != len(flights):
                return
            flights["DepDelay"] = [o.get("DEP_DELAY") if isinstance(o, dict) else None for o in outcomes]
            self.past = None

    # Used to read every flight kept so far, with its delay when known
    def table(self) -> pd.DataFrame:
        with self.lock:
            if self.past is None:
                self.past = pd.concat(self.flights.values(), ignore_index=True) if self.flights else pd.DataFrame(columns=PAST_COLUMNS)
            return self.past

    # Used at startup: the live requests and labels the API saved (app.py), so a restart keeps the delays received
    def load(self, log_dir: Path) -> None:
        for kind, add in (("classify", lambda r: self.add_request(r.get("request_id"), r["instances"])),
                          ("labels", lambda r: self.add_labels(r.get("request_id"), r.get("outcomes")))):
            path = log_dir / f"{kind}.jsonl"
            if not path.exists():
                continue
            with path.open() as f:
                for line in f:
                    try:
                        add(json.loads(line))
                    except (ValueError, KeyError, TypeError, AttributeError):   # a bad line is skipped, as in monitor.py
                        continue


# Used to turn the flights of a request into the given features, in that order. Any field can be null.
# PrevDayDepDelay comes from the delays in past (none given = no delays known, so it is null).
def request_features(instances: list[dict[str, Any]], features: list[str], past: PastDelays | None = None) -> pd.DataFrame:
    # dtype=object keeps each value as sent: a null in one flight would otherwise turn the other IDs into floats (19805 -> "19805.0")
    df = pd.DataFrame(instances, dtype=object).rename(columns=PREZIP_NAMES)
    if "PrevDayDepDelay" in features:
        df["PrevDayDepDelay"] = prev_day_dep_delay(df, past.table() if past else pd.DataFrame(columns=PAST_COLUMNS))
    return build_features(df, features)
