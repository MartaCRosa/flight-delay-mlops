"""Inference API: POST /classify returns the delay severity of a batch of flights.

The request uses the BTS field names (DL_SelectFields, e.g. ORIGIN, CRS_DEP_TIME). They are renamed
to the names of our training data (PREZIP, e.g. Origin, CRSDepTime) and go through the same
build_features as training. The features come from the model signature, not from a fixed list.

Usage (from the repository root):
    MLFLOW_TRACKING_URI=sqlite:///src/mlflow/mlflow.db uvicorn src.serve.app:app

Environment variables:
    MLFLOW_TRACKING_URI     MLflow server (or local store) where the model is registered
"""

from typing import Any

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.common_functions import DERIVED, build_features
from src.train.prepare_dataset import LABELS

# BTS field names in the request -> names in our training data, for every pre-departure column we download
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

# Model to serve: a version registered in MLflow by train.py
MODEL_URI = "models:/flight-delay-classifier/1"
model = mlflow.sklearn.load_model(MODEL_URI)
FEATURES = mlflow.models.get_model_info(MODEL_URI).signature.inputs.input_names()
# request fields the model needs: the raw column of each feature, with its BTS name
raw_columns = {DERIVED.get(f, f) for f in FEATURES}
REQUIRED = sorted(bts for bts, ours in BTS_NAMES.items() if ours in raw_columns)

app = FastAPI(title="Flight delay classifier")


class ClassifyRequest(BaseModel):
    instances: list[dict[str, Any]] = Field(min_length=1)



# -- Endpoints --

# by calling /classify with a list of instances, the user gets a list of classifications (one per instance)
@app.post("/classify")
def classify(request: ClassifyRequest) -> dict[str, list[str]]:
    missing = [{"instance": i, "missing": [f for f in REQUIRED if f not in inst]}
               for i, inst in enumerate(request.instances) if any(f not in inst for f in REQUIRED)]
    if missing:
        raise HTTPException(422, detail={"missing_fields": missing})

    raw = pd.DataFrame(request.instances).rename(columns=BTS_NAMES)
    try:
        X = build_features(raw, FEATURES)
    except (ValueError, TypeError) as exc:   # e.g. text where a number is expected
        raise HTTPException(422, detail=f"invalid values: {exc}") from exc
    return {"classifications": [LABELS[p] for p in model.predict(X)]}

# by calling /health, the user gets a simple status message and the model URI
@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model": MODEL_URI}
