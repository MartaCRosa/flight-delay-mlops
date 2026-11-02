import os
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.common_functions import LABELS, build_features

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
        # dtype=object keeps each value as sent: a null in one flight would otherwise turn the other IDs into floats (19805 -> "19805.0")
        X = build_features(pd.DataFrame(request.instances, dtype=object), FEATURES)
    except (KeyError, ValueError, TypeError) as exc:
        raise HTTPException(422, detail=f"invalid request: {exc}") from exc
    return {"classifications": [LABELS[p] for p in model.predict(X)]}

# by calling /health, the user gets a simple status message and the model URI
@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model": MODEL_URI}
