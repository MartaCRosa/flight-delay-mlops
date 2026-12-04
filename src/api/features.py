"""The model input of a /classify request: used by the API (app.py) and by the monitoring (monitor.py), so the drift
is measured on exactly what the model sees."""
from typing import Any

import pandas as pd

from src.common_functions import avg_dep_delay, build_features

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

# Features computed here from the flights of the request instead of being sent (a value sent for them is replaced).
# AvgDepDelay: each flight gets the mean DepDelay of the other flights of the request that took off from its Origin
# in the AVG_DEP_DELAY_WINDOW minutes (common_functions.py) before its scheduled departure (needs Year, Month,
# DayofMonth, CRSDepTime, Origin; flights with a null DepDelay have not taken off).
COMPUTED = {"AvgDepDelay": avg_dep_delay}


# Used to turn the flights of a request into the given features, in that order. Any field can be null.
def request_features(instances: list[dict[str, Any]], features: list[str]) -> pd.DataFrame:
    # dtype=object keeps each value as sent: a null in one flight would otherwise turn the other IDs into floats (19805 -> "19805.0")
    df = pd.DataFrame(instances, dtype=object).rename(columns=PREZIP_NAMES)
    for name, compute in COMPUTED.items():
        if name in features:
            df[name] = compute(df)
    return build_features(df, features)
