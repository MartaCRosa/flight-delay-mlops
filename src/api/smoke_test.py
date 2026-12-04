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

# The example flight of the leaderboard page: its 36 fields, with the original BTS names (UPPER_SNAKE), exactly as sent.
FLIGHT = {
    "FL_DATE": "2024-01-08", "YEAR": 2024, "QUARTER": 1, "MONTH": 1, "DAY_OF_MONTH": 8, "DAY_OF_WEEK": 1,
    "OP_UNIQUE_CARRIER": "9E", "OP_CARRIER_AIRLINE_ID": 20363, "OP_CARRIER": "9E", "TAIL_NUM": "N485PX",
    "OP_CARRIER_FL_NUM": 4801,
    "ORIGIN_AIRPORT_ID": 12953, "ORIGIN_AIRPORT_SEQ_ID": 1295304, "ORIGIN_CITY_MARKET_ID": 31703, "ORIGIN": "LGA",
    "ORIGIN_CITY_NAME": "New York, NY", "ORIGIN_STATE_ABR": "NY", "ORIGIN_STATE_FIPS": 36, "ORIGIN_STATE_NM": "New York",
    "ORIGIN_WAC": 22,
    "DEST_AIRPORT_ID": 13871, "DEST_AIRPORT_SEQ_ID": 1387102, "DEST_CITY_MARKET_ID": 33316, "DEST": "OMA",
    "DEST_CITY_NAME": "Omaha, NE", "DEST_STATE_ABR": "NE", "DEST_STATE_FIPS": 31, "DEST_STATE_NM": "Nebraska",
    "DEST_WAC": 65,
    "CRS_DEP_TIME": 856, "DEP_TIME_BLK": "0800-0859", "CRS_ARR_TIME": 1135, "ARR_TIME_BLK": "1100-1159",
    "CRS_ELAPSED_TIME": 219.0, "DISTANCE": 1148.0, "DISTANCE_GROUP": 5,
}
# The same flight with a null field and an airport not in 2022-2023: the leaderboard warns that both will be sent
INSTANCES = [FLIGHT, {**FLIGHT, "TAIL_NUM": None, "ORIGIN": "XXX"}]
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
