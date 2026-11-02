"""Inference API: POST /classify returns the delay severity of a batch of flights.

The request uses the BTS field names (DL_SelectFields, e.g. ORIGIN, CRS_DEP_TIME). NameConverter
renames them to the names of our training data (PREZIP, e.g. Origin, CRSDepTime) and they go through
the same build_features as training. The features come from the model signature, not from a fixed list.
The answer is the list of classifications, or 422 if the request can't be classified.

Usage (from the repository root):
    uvicorn src.serve.app:app

Settings (.env): MLFLOW_TRACKING_URI and MODEL_URI (the model to serve, registered by train.py).
"""

import os
from pathlib import Path
from typing import Any

import mlflow
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.common_functions import LABELS, NameConverter, build_features

load_dotenv(Path(__file__).resolve().parents[2] / ".env")
mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
MODEL_URI = os.environ["MODEL_URI"]
model = mlflow.sklearn.load_model(MODEL_URI)

# The model signature lists the features it expects, which are the derived columns of our training data.
FEATURES = mlflow.models.get_model_info(MODEL_URI).signature.inputs.input_names()

app = FastAPI(title="Flight delay classifier")


class ClassifyRequest(BaseModel):
    instances: list[dict[str, Any]]



# -- Endpoints --

# by calling /classify with a list of instances, the user gets a list of classifications (one per instance)
@app.post("/classify")
def classify(request: ClassifyRequest) -> dict[str, list[str]]:
    try:
        X = build_features(NameConverter.to_prezip(request.instances), FEATURES)
    except (KeyError, ValueError, TypeError) as exc:
        raise HTTPException(422, detail=f"invalid request: {exc}") from exc
    return {"classifications": [LABELS[p] for p in model.predict(X)]}

# by calling /health, the user gets a simple status message and the model URI
@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model": MODEL_URI}
