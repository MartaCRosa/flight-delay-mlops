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

# AvgDepDelay (avg_dep_delay below): minutes of departures before the scheduled time that are averaged.
# Training (src/data/past_delays.py) and the API use this same value.
AVG_DEP_DELAY_WINDOW = 240

# PrevDayDepDelay (prev_day_dep_delay below): the delays averaged are those of this many days before the flight's date.
# The leaderboard sends the real DEP_DELAY of its flights to /labels about a day after asking for them, so the API only
# knows the delays of earlier days: training uses the same lag.
PREV_DAY_LAG = 1

# Separates the airports in one sorted array of keys: airport code * AIRPORT_STRIDE + minutes.
# Must be larger than any time in minutes since 1970 (~1e9 is the year 3870).
AIRPORT_STRIDE = 10**9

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


# Used to compute AvgDepDelay for every row of df, in training (all the flights) and in the API (the flights of one request).
def avg_dep_delay(df: pd.DataFrame, window: int = AVG_DEP_DELAY_WINDOW) -> pd.Series:
    """Mean DepDelay of the other flights of df that actually took off from the same Origin in [t - window, t).

    t is the flight's scheduled departure (Year, Month, DayofMonth, CRSDepTime, local time at the origin).
    The actual departure of a flight is its scheduled time + DepDelay (BTS: DepDelay = DepTime - CRSDepTime, in minutes),
    so a flight still on the ground at t, or with a null DepDelay, does not count. The flight itself never counts.
    NaN when no flight took off in the window, or when the flight's Origin, date or CRSDepTime is missing or invalid.
    Vectorised: one sort + two binary searches, no loop over airports or flights.
    """
    year, month, day, hhmm, delay = (_numbers(df, c) for c in ("Year", "Month", "DayofMonth", "CRSDepTime", "DepDelay"))
    origin = df["Origin"] if "Origin" in df.columns else pd.Series(np.nan, index=df.index)
    airport = origin.astype("category").cat.codes.to_numpy(np.int64)   # -1 = missing
    dates = pd.to_datetime(pd.DataFrame({"year": year, "month": month, "day": day}), errors="coerce")   # invalid -> NaT

    # rows that can be placed in time: scheduled departure in minutes since 1970-01-01
    known = (airport >= 0) & dates.notna().to_numpy() & ~np.isnan(hhmm)
    days = (dates - pd.Timestamp("1970-01-01")).dt.days.fillna(0).to_numpy(np.int64)
    hhmm = np.nan_to_num(hhmm).astype(np.int64)
    scheduled = days * 1440 + (hhmm // 100) * 60 + hhmm % 100   # 2400 -> 1440 = midnight of the next day
    departed = known & ~np.isnan(delay)
    actual = scheduled + np.where(departed, delay, 0).astype(np.int64)

    # departures of all airports in one array, sorted by (airport, actual time), with the running sum of their delays
    keys = (airport * AIRPORT_STRIDE + actual)[departed]
    order = np.argsort(keys, kind="stable")
    keys = keys[order]
    cumsum = np.concatenate([[0.0], np.cumsum(delay[departed][order])])

    # departures of the same airport with actual time in [scheduled - window, scheduled)
    query = airport * AIRPORT_STRIDE + scheduled
    hi = np.searchsorted(keys, query, side="left")            # first departure at or after the scheduled time
    lo = np.searchsorted(keys, query - window, side="left")   # first departure inside the window
    total = cumsum[hi] - cumsum[lo]
    count = (hi - lo).astype(np.float64)

    # the flight itself is inside its own window only when it left early: take it out
    own = departed & (actual < scheduled) & (actual >= scheduled - window)
    total[own] -= delay[own]
    count[own] -= 1

    with np.errstate(invalid="ignore", divide="ignore"):
        avg = np.where(known & (count > 0), total / count, np.nan)
    return pd.Series(avg, index=df.index, name="AvgDepDelay")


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
