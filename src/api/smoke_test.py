"""Smoke test of a running /classify API: waits for /health, then sends a valid and an invalid request.

    python -m src.api.smoke_test http://localhost:8000

The deploy job runs it inside the API container; it also works from any machine that reaches the API.
"""
import json
import sys
import time
import urllib.error
import urllib.request

from src.common_functions import LABELS

# Three real flights around midnight of 2023-09-30 (test months), with the raw fields of the evaluation requests (PREZIP names).
# The API computes AvgDepDelay from the flights of the request: DEN->CLT took off at 23:55 (-4) and DEN->PHL at 23:57 (-8),
# so DEN->PHL gets -4 and DEN->CLT gets -8 (DEN->PHL left early, before 23:59). SEA->MSP has no earlier departure from SEA
# in the request (null); its DepDelay is null, as a flight that has not taken off yet.
INSTANCES = [
    {"Year": 2023, "Month": 9, "DayofMonth": 30, "Quarter": 3, "DayOfWeek": 6, "CRSDepTime": 2359, "CRSArrTime": 515,
        "Origin": "DEN", "Dest": "CLT", "DOT_ID_Reporting_Airline": 19805, "Distance": 1337.0, "CRSElapsedTime": 196.0,
        "OriginWac": 82, "DestWac": 36, "OriginCityMarketID": 30325, "DestCityMarketID": 31057, "DepDelay": -4.0},
    {"Year": 2023, "Month": 10, "DayofMonth": 1, "Quarter": 4, "DayOfWeek": 7, "CRSDepTime": 5, "CRSArrTime": 538,
        "Origin": "DEN", "Dest": "PHL", "DOT_ID_Reporting_Airline": 19805, "Distance": 1558.0, "CRSElapsedTime": 213.0,
        "OriginWac": 82, "DestWac": 23, "OriginCityMarketID": 30325, "DestCityMarketID": 34100, "DepDelay": -8.0},
    {"Year": 2023, "Month": 10, "DayofMonth": 1, "Quarter": 4, "DayOfWeek": 7, "CRSDepTime": 30, "CRSArrTime": 543,
        "Origin": "SEA", "Dest": "MSP", "DOT_ID_Reporting_Airline": 19790, "Distance": 1399.0, "CRSElapsedTime": 193.0,
        "OriginWac": 93, "DestWac": 63, "OriginCityMarketID": 30559, "DestCityMarketID": 31650, "DepDelay": None},
]
STARTUP_TIMEOUT = 300   # seconds: the API only answers after loading the model from MLflow


# Used to wait until the API has loaded the model and answers /health
def wait_until_up(base: str) -> dict:
    deadline = time.monotonic() + STARTUP_TIMEOUT
    while True:
        try:
            with urllib.request.urlopen(f"{base}/health", timeout=5) as r:
                return json.load(r)
        except OSError:   # not listening yet, or not ready
            if time.monotonic() > deadline:
                sys.exit(f"{base}/health did not answer within {STARTUP_TIMEOUT}s")
            time.sleep(5)


# Used to send one request to /classify; returns the HTTP status and the JSON body (None on an error status)
def classify(base: str, body: dict) -> tuple[int, dict | None]:
    request = urllib.request.Request(f"{base}/classify", data=json.dumps(body).encode(),
                                        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=60) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as exc:
        return exc.code, None


def main() -> None:
    base = sys.argv[1].rstrip("/")
    print("health:", wait_until_up(base))

    # a valid request gets one known class per flight, in the same order
    status, body = classify(base, {"instances": INSTANCES})
    classes = (body or {}).get("classifications", [])
    if status != 200 or len(classes) != len(INSTANCES) or not set(classes) <= set(LABELS.values()):
        sys.exit(f"valid request failed: HTTP {status}, {body}")

    # a flight without its fields is rejected with 422, not a crash
    status, _ = classify(base, {"instances": [{}]})
    if status != 422:
        sys.exit(f"invalid request: expected HTTP 422, got {status}")

    print("smoke test passed:", classes)


if __name__ == "__main__":
    main()
