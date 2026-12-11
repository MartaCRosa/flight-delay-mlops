import numpy as np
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

# PrevDayDepDelay (prev_day_dep_delay below): the delays averaged are those of this many days before the flight's date.
# The leaderboard sends the real DEP_DELAY of its flights to /labels about a day after asking for them, so the API only
# knows the delays of earlier days: training uses the same lag.
PREV_DAY_LAG = 1

# Names of the target classes: the model predicts 0/1/2 (XGBoost needs numeric classes), the API answers with names.
LABELS = {0: "on_time", 1: "moderate_delay", 2: "severe_delay"}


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


# Used to read a column as numbers: missing column, null or text that is not a number -> NaN
def _numbers(df: pd.DataFrame, col: str) -> np.ndarray:
    if col not in df.columns:
        return np.full(len(df), np.nan)
    return pd.to_numeric(df[col], errors="coerce").to_numpy(np.float64)


# Used to read the scheduled date of each row (Year, Month, DayofMonth): missing or invalid -> NaT
def _dates(df: pd.DataFrame) -> pd.Series:
    parts = pd.DataFrame({"year": _numbers(df, "Year"), "month": _numbers(df, "Month"), "day": _numbers(df, "DayofMonth")},
                         index=df.index)
    return pd.to_datetime(parts, errors="coerce")


# Used to read the Origin of each row as text: missing column or null -> <NA>
def _origins(df: pd.DataFrame) -> pd.Series:
    origin = df["Origin"] if "Origin" in df.columns else pd.Series(pd.NA, index=df.index)
    return origin.astype("string")


# Used to compute PrevDayDepDelay for every row of flights: in training, flights and past are all the flights; in the
# API, past is the flights whose real delays came to /labels.
def prev_day_dep_delay(flights: pd.DataFrame, past: pd.DataFrame, lag: int = PREV_DAY_LAG) -> pd.Series:
    """Mean DepDelay of the flights of past scheduled to leave the same Origin lag days before each flight's date.

    Flights of past with a null DepDelay do not count. NaN when none left that Origin on that day, or when the flight's
    Origin or date is missing.
    """
    delays = pd.DataFrame({"Origin": _origins(past), "date": _dates(past), "DepDelay": _numbers(past, "DepDelay")})
    daily = delays.dropna().groupby(["Origin", "date"])["DepDelay"].mean()
    keys = pd.MultiIndex.from_arrays([_origins(flights), _dates(flights) - pd.Timedelta(days=lag)])
    return pd.Series(daily.reindex(keys).to_numpy(), index=flights.index, name="PrevDayDepDelay")
