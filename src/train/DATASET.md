# Training dataset

`src/train/train.py` reads one parquet file, `data/processed/flights_train.parquet` (not in git).

- **Rows:** one per flight from 2022–2023; only flights not cancelled, not diverted and with a recorded `ArrDelay`. It must cover train (before 2023-07), validation (Jul–Sep 2023) and test (from 2023-10).
- **`DelaySeverity`:** the target, as text: `on_time` (< 15 min), `moderate_delay` (15–59 min), `severe_delay` (≥ 60 min).
- **`FlightDate`:** the flight date, used only for the split.
- **Every other column is a feature:** pre-departure information only. Numeric columns as int/float; nominal ones as category or text, and codes that look like numbers (e.g. `Flight_Number_Reporting_Airline`) as text.
- **Provisional file:** built from June, August and November 2023 with the reduced features from notebook 02. To replace it, write Marta's parquet to the same path.
