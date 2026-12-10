import json
import os
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mlflow
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict

from src.api.features import PastDelays, request_features
from src.common_functions import LABELS

load_dotenv(Path(__file__).resolve().parents[2] / ".env")
mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
MODEL_URI = os.environ["MODEL_URI"]
model = mlflow.sklearn.load_model(MODEL_URI)

# The model signature lists the features it expects, which are the derived columns of our training data.
FEATURES = mlflow.models.get_model_info(MODEL_URI).signature.inputs.input_names()

# The leaderboard's live requests are saved for the monitoring, one JSON line each: api_logs/classify.jsonl (flights +
# predictions) and api_logs/labels.jsonl (real outcomes, a few hours later), linked by request_id.
# Sandbox requests (the same January sample every 5 minutes) are not saved, so they stay out of the live data.
LOG_DIR = Path("api_logs")
log_lock = threading.Lock()   # requests run in parallel threads: one write at a time

# The real delays of the live flights (from /labels), for PrevDayDepDelay: the saved logs bring back the ones received
# before this start, and every new /labels adds more.
past = PastDelays()
past.load(LOG_DIR)

# System metrics, read by Prometheus at /metrics (the model metrics come from monitor.py)
REQUESTS = Counter("api_requests_total", "Requests answered, per path and HTTP status", ["path", "status"])
LATENCY = Histogram("api_request_seconds", "Time to answer a request, per path", ["path"])
FLIGHTS = Counter("api_classified_flights_total", "Flights classified, per mode", ["mode"])
for mode in ("live", "sandbox"):
    FLIGHTS.labels(mode)   # starts at 0, so "no live flights in the last hour" can be measured from the start

app = FastAPI(title="Flight delay classifier")


# Used to count and time every request (an unexpected error counts as a 500)
@app.middleware("http")
async def measure(request: Request, call_next):
    path, start = request.url.path, time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        REQUESTS.labels(path, 500).inc()
        raise
    REQUESTS.labels(path, response.status_code).inc()
    LATENCY.labels(path).observe(time.perf_counter() - start)
    return response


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
# The instances become the model input in features.py (BTS names -> our names, PrevDayDepDelay from the past delays).
@app.post("/classify")
def classify(request: ClassifyRequest) -> dict[str, list[str]]:
    try:
        X = request_features(request.instances, FEATURES, past)
    except (KeyError, ValueError, TypeError) as exc:
        raise HTTPException(422, detail=f"invalid request: {exc}") from exc
    classifications = [LABELS[p] for p in model.predict(X)]
    FLIGHTS.labels(request.mode or "none").inc(len(classifications))
    if request.mode == "live":
        save_live("classify", {**request.model_dump(), "classifications": classifications})
        past.add_request(request.request_id, request.instances)   # its real delays come later to /labels
    return {"classifications": classifications}

# after scoring, the leaderboard sends here the real outcomes of the flights of a request (request_id, mode, labels,
# outcomes); it only needs HTTP 200
@app.post("/labels")
def labels(body: dict[str, Any]) -> dict[str, str]:
    if body.get("mode") == "live":
        save_live("labels", body)
        past.add_labels(body.get("request_id"), body.get("outcomes"))   # DEP_DELAY of each flight, for PrevDayDepDelay
    return {"status": "received"}

# by calling /health, the user gets a simple status message and the model URI
@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model": MODEL_URI}

# Prometheus reads the system metrics here, in its text format
@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
