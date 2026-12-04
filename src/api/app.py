import json
import os
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict

from src.common_functions import LABELS, avg_dep_delay, build_features

load_dotenv(Path(__file__).resolve().parents[2] / ".env")
mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
MODEL_URI = os.environ["MODEL_URI"]
model = mlflow.sklearn.load_model(MODEL_URI)

# The model signature lists the features it expects, which are the derived columns of our training data.
FEATURES = mlflow.models.get_model_info(MODEL_URI).signature.inputs.input_names()

# Features computed here from the flights of the request instead of being sent (a value sent for them is replaced).
COMPUTED = {"AvgDepDelay": avg_dep_delay}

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

# The leaderboard's live requests are saved for the monitoring, one JSON line each: api_logs/classify.jsonl (flights +
# predictions) and api_logs/labels.jsonl (real outcomes, a few hours later), linked by request_id.
# Sandbox requests (the same January sample every 5 minutes) are not saved, so they stay out of the live data.
LOG_DIR = Path("api_logs")
log_lock = threading.Lock()   # requests run in parallel threads: one write at a time

app = FastAPI(title="Flight delay classifier")


class ClassifyRequest(BaseModel):
    model_config = ConfigDict(extra="allow")   # other fields the leaderboard sends are kept in the saved request
    instances: list[dict[str, Any]]
    request_id: str | None = None
    mode: str | None = None   # "live" or "sandbox"


# Used to append one live request to api_logs/<kind>.jsonl, with the time it arrived
def save_live(kind: str, record: dict[str, Any]) -> None:
    line = json.dumps({"received_at": datetime.now(UTC).isoformat(), **record}, default=str)
    with log_lock:
        LOG_DIR.mkdir(exist_ok=True)
        with (LOG_DIR / f"{kind}.jsonl").open("a") as f:
            f.write(line + "\n")



# -- Endpoints --

# by calling /classify with a list of instances, the user gets a list of classifications (one per instance).
# AvgDepDelay is computed over the instances of the request: each flight gets the mean DepDelay of the other flights
# of the request that took off from its Origin in the AVG_DEP_DELAY_WINDOW minutes (common_functions.py) before its scheduled departure (needs Year, Month,
# DayofMonth, CRSDepTime, Origin; flights with a null DepDelay have not taken off). Any field can be null.
@app.post("/classify")
def classify(request: ClassifyRequest) -> dict[str, list[str]]:
    try:
        # dtype=object keeps each value as sent: a null in one flight would otherwise turn the other IDs into floats (19805 -> "19805.0")
        df = pd.DataFrame(request.instances, dtype=object).rename(columns=PREZIP_NAMES)
        for name, compute in COMPUTED.items():
            if name in FEATURES:
                df[name] = compute(df)
        X = build_features(df, FEATURES)
    except (KeyError, ValueError, TypeError) as exc:
        raise HTTPException(422, detail=f"invalid request: {exc}") from exc
    classifications = [LABELS[p] for p in model.predict(X)]
    if request.mode == "live":
        save_live("classify", {**request.model_dump(), "classifications": classifications})
    return {"classifications": classifications}

# after scoring, the leaderboard sends here the real outcomes of the flights of a request (request_id, mode, labels,
# outcomes); it only needs HTTP 200
@app.post("/labels")
def labels(body: dict[str, Any]) -> dict[str, str]:
    if body.get("mode") == "live":
        save_live("labels", body)
    return {"status": "received"}

# by calling /health, the user gets a simple status message and the model URI
@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model": MODEL_URI}
