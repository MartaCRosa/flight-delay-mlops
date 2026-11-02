"""Build the model input from the raw BTS (Bureau of Transportation Statistics) columns, in one place for training and serving.

The model is not fed the raw columns as they come: the scheduled times (HHMM) become
minutes since midnight and the nominal IDs (airline, airports, markets, WAC) become text.

Usage:
    from src.common_functions import build_features
    X = build_features(df, ["Month", "CRSDepMinutes", "Origin", "DOT_ID_Reporting_Airline"])
"""

import pandas as pd

# Derived features and the raw column each one is computed from.
DERIVED = {
    "CRSDepMinutes": "CRSDepTime",
    "CRSArrMinutes": "CRSArrTime",
}

# Nominal columns: their values are labels, not quantities, so they are kept as text.
CATEGORICAL = {
    "DOT_ID_Reporting_Airline", "Tail_Number", "Flight_Number_Reporting_Airline",
    "Origin", "OriginCityMarketID", "OriginWac",
    "Dest", "DestCityMarketID", "DestWac",
}

# Names of the target classes: the model predicts 0/1/2 (XGBoost needs numeric classes), the API answers with names.
LABELS = {0: "on_time", 1: "moderate_delay", 2: "severe_delay"}

# BTS field names in a /classify request -> names in our training data, for every pre-departure column we download
# (FL_DATE is left out: it is not used as a feature)
BTS_NAMES = {
    "YEAR": "Year", "QUARTER": "Quarter", "MONTH": "Month", "DAY_OF_MONTH": "DayofMonth", "DAY_OF_WEEK": "DayOfWeek",
    "OP_CARRIER_AIRLINE_ID": "DOT_ID_Reporting_Airline", "TAIL_NUM": "Tail_Number",
    "OP_CARRIER_FL_NUM": "Flight_Number_Reporting_Airline",
    "ORIGIN": "Origin", "ORIGIN_CITY_MARKET_ID": "OriginCityMarketID", "ORIGIN_WAC": "OriginWac",
    "DEST": "Dest", "DEST_CITY_MARKET_ID": "DestCityMarketID", "DEST_WAC": "DestWac",
    "CRS_DEP_TIME": "CRSDepTime", "CRS_ARR_TIME": "CRSArrTime",
    "CRS_ELAPSED_TIME": "CRSElapsedTime", "DISTANCE": "Distance",
}


# Used to convert the HHMM scheduled times to minutes since midnight.
def hhmm_to_minutes(t: pd.Series) -> pd.Series:
    """HHMM -> minutes since midnight (2400 -> 0)."""
    t = t % 2400
    return (t // 100) * 60 + t % 100


# Used to turn raw BTS rows into the model input.
def build_features(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Return the given features, in that order: nominal columns as text, the rest as float.

    A derived feature already in df is used as it is; otherwise it is computed from its raw column.
    """
    out = {}
    for f in features:
        col = df[f] if f in df.columns else hhmm_to_minutes(df[DERIVED[f]])
        # numeric columns as float, so /classify can send missing values (int columns can't hold NaN)
        out[f] = col.astype(str) if f in CATEGORICAL else col.astype("float64")
    return pd.DataFrame(out)
