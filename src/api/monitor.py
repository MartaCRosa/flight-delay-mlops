"""Monitoring of the deployed model, from the live requests and labels the API saves in api_logs/ (app.py).

    python -m src.api.monitor

Every minute it reads the new lines of api_logs/classify.jsonl and labels.jsonl and exposes on :8001/metrics, for Prometheus:
    input drift       last 24 h of requests: PSI of each feature against the training data, share of never seen values
    prediction drift  last 24 h of requests: share of each predicted class
    performance       the 24 h of requests before the last one with labels (labels come the next day):
                      macro-F1, F1 of each class, macro-F1 of each carrier and origin airport
The reference is the reference.json of the model in production (train.py): its values are exposed next to the live
ones (label source="reference"), so the dashboards and the alerts compare the two.
"""
import json
import logging
import os
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from prometheus_client import Gauge, start_http_server
from sklearn.metrics import f1_score

from src.api.features import PastDelays, request_features
from src.common_functions import LABELS

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

LOG_DIR = Path("api_logs")      # the API's api-logs volume
PORT = 8001
EVERY = 60                      # seconds between two reads of the logs
WINDOW = timedelta(hours=24)    # data each metric is computed on (the leaderboard also ranks on the last 24 h)
KEEP = timedelta(hours=72)      # how long a request waits for its labels
TOP_CATEGORIES = 20             # PSI of a categorical feature: its 20 most frequent training values + "other"
MIN_GROUP_FLIGHTS = 100         # a carrier / airport with fewer labeled flights in the window gets no F1 (too noisy)
EPS = 1e-4                      # share used for an empty bin in the PSI (log(0) is undefined)
CLASSES = list(LABELS.values())

FLIGHTS = Gauge("monitor_flights", "Flights in the window", ["window"])   # requests | labeled
PSI = Gauge("monitor_feature_psi", "PSI of a feature, last 24 h of requests vs training", ["feature"])
UNSEEN = Gauge("monitor_feature_unseen_share", "Share of values never seen in training, last 24 h of requests", ["feature"])
PREDICTED = Gauge("monitor_predicted_share", "Share of each predicted class", ["label", "source"])
F1_MACRO = Gauge("monitor_f1_macro", "Macro-F1", ["source"])
CLASS_F1 = Gauge("monitor_class_f1", "F1 of each class", ["label", "source"])
GROUP_F1 = Gauge("monitor_group_f1_macro", "Macro-F1 of each carrier / origin airport", ["group", "value", "source"])

log = logging.getLogger("monitor")

# request_id -> (when it arrived, one row per flight: monitored columns, carrier code, predicted and true class)
requests: dict[str, tuple[datetime, pd.DataFrame]] = {}
offsets = {"classify": 0, "labels": 0}   # bytes of each log already read
past = PastDelays()   # the real delays of the live flights, for PrevDayDepDelay: the same table as the API's


# Used to read only what the API wrote since the last call
def new_records(kind: str):
    """Yield the complete lines added to api_logs/<kind>.jsonl since the last call, parsed."""
    path = LOG_DIR / f"{kind}.jsonl"
    if not path.exists():
        return
    with path.open("rb") as f:
        f.seek(offsets[kind])
        for line in f:
            if not line.endswith(b"\n"):   # still being written: read next time
                return
            offsets[kind] += len(line)
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                log.warning("skipped a line of %s that is not JSON: %s", path, exc)


# Used to keep the flights of one live request, with the features the model saw and its predictions
def add_request(record: dict[str, Any], columns: list[str], now: datetime) -> None:
    arrived = datetime.fromisoformat(record["received_at"])
    if arrived < now - KEEP:
        return
    flights = request_features(record["instances"], columns, past)
    past.add_request(record["request_id"], record["instances"])
    flights["code"] = [i.get("OP_UNIQUE_CARRIER") for i in record["instances"]]   # carrier code shown in the dashboards
    flights["predicted"] = record["classifications"]
    flights["true"] = None
    requests[record["request_id"]] = (arrived, flights)


# Used to add the true classes that came to /labels, in the order of the flights of the request
def add_labels(record: dict[str, Any]) -> None:
    past.add_labels(record["request_id"], record.get("outcomes"))
    _, flights = requests.get(record["request_id"], (None, None))
    if flights is not None and len(record["labels"]) == len(flights):
        flights["true"] = record["labels"]


# Used to join the flights of the requests that arrived in (start, end]
def window(start: datetime, end: datetime, labeled: bool = False) -> pd.DataFrame:
    parts = [f for t, f in requests.values() if start < t <= end and (not labeled or f["true"].notna().all())]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


# Used to put the live and the training values of a feature in the same bins
def bin_shares(col: pd.Series, ref: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """(live, reference) shares. Numeric: nulls + the bins of the training deciles. Categorical: top values + other."""
    if "edges" in ref:
        values = col.dropna()
        counts, _ = np.histogram(values, bins=[-np.inf, *ref["edges"], np.inf])
        null = col.isna().mean()
        live = np.r_[null, (1 - null) * counts / max(len(values), 1)]
        reference = np.r_[ref["null_share"], (1 - ref["null_share"]) * np.array(ref["shares"])]
    else:
        top = sorted(ref["shares"], key=ref["shares"].get, reverse=True)[:TOP_CATEGORIES]
        live_top = col.value_counts(normalize=True).reindex(top, fill_value=0).to_numpy()
        ref_top = np.array([ref["shares"][v] for v in top])
        live, reference = np.r_[live_top, 1 - live_top.sum()], np.r_[ref_top, 1 - ref_top.sum()]
    return live, reference


# Population Stability Index: 0 = same distribution; > 0.25 is usually read as a large change
def psi(live: np.ndarray, reference: np.ndarray) -> float:
    live, reference = np.clip(live, EPS, None), np.clip(reference, EPS, None)
    return float(np.sum((live - reference) * np.log(live / reference)))


# Used to set the reference values, which do not change while the same model is in production
def set_reference(ref: dict[str, Any]) -> None:
    test = ref["test"]
    F1_MACRO.labels("reference").set(test["metrics"]["f1_macro"])
    for label in CLASSES:
        CLASS_F1.labels(label, "reference").set(test["metrics"][f"f1_{label}"])
        PREDICTED.labels(label, "reference").set(test["predicted_shares"][label])


# Used to read the new log lines and recompute every live metric
def update(ref: dict[str, Any], columns: list[str]) -> None:
    now = datetime.now(UTC)
    # A record the monitor cannot use (missing request_id, labels, ...) is skipped: the line is already read, so it is
    # not retried, and one bad line can not stop the monitor (it would fail on it again after every restart)
    handlers = {"classify": lambda record: add_request(record, columns, now), "labels": add_labels}
    for kind, handle in handlers.items():
        for record in new_records(kind):
            try:
                handle(record)
            except (KeyError, TypeError, ValueError, AttributeError) as exc:   # fields missing or of the wrong type
                log.warning("skipped a %s record (request_id %s): %r", kind, record.get("request_id")
                            if isinstance(record, dict) else None, exc)
    for request_id in [r for r, (t, _) in requests.items() if t < now - KEEP]:
        del requests[request_id]

    # Drift: the requests of the last 24 h against the training data (no labels needed). No requests = no values (NaN).
    recent = window(now - WINDOW, now)
    FLIGHTS.labels("requests").set(len(recent))
    PSI.clear()
    UNSEEN.clear()
    if not recent.empty:
        for feature, feature_ref in ref["features"].items():
            PSI.labels(feature).set(psi(*bin_shares(recent[feature], feature_ref)))
            if "edges" not in feature_ref:   # categorical
                UNSEEN.labels(feature).set((~recent[feature].isin(list(feature_ref["shares"]))).mean())
    predicted = recent["predicted"].value_counts(normalize=True) if not recent.empty else None
    for label in CLASSES:
        PREDICTED.labels(label, "live").set(predicted.get(label, 0.0) if predicted is not None else float("nan"))

    # Performance: the 24 h of requests before the last one with labels
    last = max((t for t, f in requests.values() if f["true"].notna().all()), default=None)
    labeled = window(last - WINDOW, last, labeled=True) if last else pd.DataFrame()
    FLIGHTS.labels("labeled").set(len(labeled))
    log.info("last 24 h of requests: %d flights | labeled window: %d flights", len(recent), len(labeled))
    GROUP_F1.clear()   # the carriers / airports in the window change
    if labeled.empty:   # no labels yet: no values (NaN)
        F1_MACRO.labels("live").set(float("nan"))
        for label in CLASSES:
            CLASS_F1.labels(label, "live").set(float("nan"))
        return
    F1_MACRO.labels("live").set(macro_f1(labeled))
    for label, f1 in zip(CLASSES, f1_score(labeled["true"], labeled["predicted"], labels=CLASSES, average=None)):
        CLASS_F1.labels(label, "live").set(f1)
    for group, col in ref["groups"].items():
        group_ref = ref["test"]["f1_macro_by_group"][group]
        for value, flights in labeled.groupby(col):
            if len(flights) < MIN_GROUP_FLIGHTS:
                continue
            shown = flights["code"].iloc[0] if group == "carrier" else value   # "9E" instead of "20363"
            GROUP_F1.labels(group, shown, "live").set(macro_f1(flights))
            if value in group_ref:
                GROUP_F1.labels(group, shown, "reference").set(group_ref[value])


# Macro-F1 of some labeled flights
def macro_f1(flights: pd.DataFrame) -> float:
    return f1_score(flights["true"], flights["predicted"], labels=CLASSES, average="macro")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    # The reference of the model the API serves: reference.json of the run that trained it
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    model_uri = os.environ["MODEL_URI"]
    ref = mlflow.artifacts.load_dict(f"runs:/{mlflow.models.get_model_info(model_uri).run_id}/reference.json")
    columns = list(dict.fromkeys([*ref["features"], *ref["groups"].values()]))   # features + group columns, once each
    log.info("reference of %s loaded: %d features", model_uri, len(ref["features"]))

    set_reference(ref)
    past.load(LOG_DIR)   # every delay received so far, for the PrevDayDepDelay of the requests read below
    start_http_server(PORT)
    while True:
        try:
            update(ref, columns)
        except Exception:   # keep /metrics up: the next minute tries again
            log.exception("update failed")
        time.sleep(EVERY)


if __name__ == "__main__":
    main()
